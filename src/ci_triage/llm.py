"""Classifier that talks to any OpenAI-compatible server.

The same code runs against Ollama on a laptop, mlx_lm.server with a
fine-tuned adapter, vLLM on a GPU box, or a hosted API. Switching is a
base_url and model name, which is what makes the comparisons fair.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import ValidationError

from .prompts import build_messages
from .result import TriageResult
from .schema import TRIAGE_JSON_SCHEMA, Triage

DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama
DEFAULT_MODEL = "qwen3.5:9b"

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
# Response formats to try, best first. If a server rejects one we fall back
# and remember the choice for the rest of the run.
_FORMATS = ("json_schema", "json_object", "none")


class ParseError(ValueError):
    pass


def parse_triage(text: Optional[str]) -> Triage:
    """Pull the JSON verdict out of a model reply, tolerating think tags and prose."""
    if not text or not text.strip():
        raise ParseError("empty response")
    cleaned = _THINK.sub("", text)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ParseError("no JSON object in response")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON ({exc.msg})") from exc
    if not isinstance(data, dict):
        raise ParseError("JSON is not an object")
    try:
        return Triage.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise ParseError(f"schema mismatch at {first.get('loc')}: {first.get('msg')}") from exc


@dataclass
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = "ollama"
    timeout: float = 120.0
    temperature: float = 0.0
    max_tokens: int = 600
    max_attempts: int = 2
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides: Any) -> "LLMConfig":
        env_extra = os.environ.get("CI_TRIAGE_EXTRA_BODY")
        config = cls(
            base_url=os.environ.get("CI_TRIAGE_BASE_URL", DEFAULT_BASE_URL),
            model=os.environ.get("CI_TRIAGE_MODEL", DEFAULT_MODEL),
            api_key=os.environ.get("CI_TRIAGE_API_KEY", "ollama"),
            timeout=float(os.environ.get("CI_TRIAGE_TIMEOUT", "120")),
            extra_body=json.loads(env_extra) if env_extra else {},
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(config, key, value)
        return config


class LLMClassifier:
    def __init__(self, config: LLMConfig, client: Any = None):
        self.config = config
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=config.base_url,
                api_key=config.api_key,
                timeout=config.timeout,
                max_retries=1,
            )
        self.client = client
        self._format_index = 0
        self.model_name = config.model
        self.name = f"{config.model} @ {config.base_url}"

    @property
    def response_format_mode(self) -> str:
        return _FORMATS[self._format_index]

    def _response_format(self) -> Optional[dict]:
        mode = self.response_format_mode
        if mode == "json_schema":
            return {
                "type": "json_schema",
                "json_schema": {"name": "triage", "schema": TRIAGE_JSON_SCHEMA, "strict": True},
            }
        if mode == "json_object":
            return {"type": "json_object"}
        return None

    def _create(self, messages: list[dict]):
        from openai import BadRequestError, UnprocessableEntityError

        while True:
            kwargs: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            }
            response_format = self._response_format()
            if response_format:
                kwargs["response_format"] = response_format
            if self.config.extra_body:
                kwargs["extra_body"] = self.config.extra_body
            try:
                return self.client.chat.completions.create(**kwargs)
            except (BadRequestError, UnprocessableEntityError) as exc:
                message = str(exc).lower()
                about_format = any(word in message for word in ("response_format", "json", "schema"))
                if response_format is None or not about_format:
                    raise
                self._format_index += 1

    def classify(self, excerpt: str, *, repo: str = "", job: str = "", step: str = "") -> TriageResult:
        messages = build_messages(excerpt, repo=repo, job=job, step=step)
        start = time.perf_counter()
        raw, error = "", ""
        prompt_tokens: Optional[int] = None
        completion_tokens: Optional[int] = None
        attempts = 0

        for attempts in range(1, self.config.max_attempts + 1):
            try:
                response = self._create(messages)
            except Exception as exc:
                # A server that is not running should stop the whole run with a
                # clear message; timeouts and bad requests only fail this job.
                if type(exc).__name__ == "APIConnectionError":
                    raise
                error = f"{type(exc).__name__}: {exc}"
                break

            usage = getattr(response, "usage", None)
            if usage is not None:
                prompt_tokens = (prompt_tokens or 0) + (getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = (completion_tokens or 0) + (getattr(usage, "completion_tokens", 0) or 0)

            raw = response.choices[0].message.content or ""
            try:
                triage = parse_triage(raw)
            except ParseError as exc:
                error = str(exc)
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"That reply was not valid ({exc}). Reply with only the JSON object."},
                ]
                continue
            return TriageResult(
                triage=triage,
                latency_ms=(time.perf_counter() - start) * 1000,
                attempts=attempts,
                raw=raw,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        return TriageResult(
            triage=None,
            latency_ms=(time.perf_counter() - start) * 1000,
            attempts=attempts,
            raw=raw,
            error=error,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
