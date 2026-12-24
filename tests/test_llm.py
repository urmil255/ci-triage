import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, BadRequestError

from ci_triage.llm import LLMClassifier, LLMConfig, ParseError, parse_triage

VALID = {
    "error_signature": "assert 25.0 == 22.5",
    "failing_test": "tests/test_cart.py::test_total",
    "summary": "The coupon is not applied.",
    "category": "real",
    "confidence": 0.9,
    "suggested_action": "Fix Cart.apply_coupon.",
}


def reply(content, prompt_tokens=100, completion_tokens=20, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeClient:
    """Stands in for openai.OpenAI; each queued item is a reply or an exception."""

    def __init__(self, queue):
        self.queue = list(queue)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def bad_request(message):
    response = httpx.Response(400, request=httpx.Request("POST", "http://test/v1/chat/completions"))
    return BadRequestError(message, response=response, body=None)


def test_parse_tolerates_think_tags_and_prose():
    text = "<think>looks like a coupon bug</think>Sure! " + json.dumps(VALID) + " Hope that helps."
    triage = parse_triage(text)
    assert triage.category == "real"
    assert triage.failing_test == "tests/test_cart.py::test_total"


def test_parse_normalizes_category_and_percent_confidence():
    triage = parse_triage(json.dumps({**VALID, "category": " Flaky ", "confidence": 85}))
    assert triage.category == "flaky"
    assert triage.confidence == pytest.approx(0.85)


@pytest.mark.parametrize("text", ["", "no json here", '{"category": "maybe"}', "[1, 2]", "{not json}"])
def test_parse_rejects_bad_replies(text):
    with pytest.raises(ParseError):
        parse_triage(text)


def test_classify_uses_json_schema_and_counts_tokens():
    client = FakeClient([reply(json.dumps(VALID))])
    result = LLMClassifier(LLMConfig(model="m"), client=client).classify("E  assert 1 == 2", repo="o/r", job="test")
    assert result.ok and result.attempts == 1
    assert result.prompt_tokens == 100 and result.completion_tokens == 20
    call = client.calls[0]
    assert call["response_format"]["type"] == "json_schema"
    assert call["temperature"] == 0.0
    assert "o/r" in call["messages"][1]["content"]


def test_classify_retries_once_after_invalid_json():
    client = FakeClient([reply("I think it's flaky"), reply(json.dumps(VALID))])
    result = LLMClassifier(LLMConfig(), client=client).classify("log")
    assert result.ok and result.attempts == 2
    assert result.prompt_tokens == 200
    assert "not valid" in client.calls[1]["messages"][-1]["content"]


def test_classify_gives_up_after_max_attempts():
    client = FakeClient([reply("nope"), reply("still nope")])
    result = LLMClassifier(LLMConfig(), client=client).classify("log")
    assert not result.ok
    assert result.attempts == 2
    assert "no JSON object" in result.error


def test_classify_falls_back_when_server_rejects_response_format():
    client = FakeClient([bad_request("response_format json_schema is not supported"), reply(json.dumps(VALID))])
    classifier = LLMClassifier(LLMConfig(), client=client)
    result = classifier.classify("log")
    assert result.ok
    assert client.calls[0]["response_format"]["type"] == "json_schema"
    assert client.calls[1]["response_format"]["type"] == "json_object"
    assert classifier.response_format_mode == "json_object"  # remembered for later calls


def test_classify_records_unrelated_bad_request_as_error():
    client = FakeClient([bad_request("context length exceeded")])
    result = LLMClassifier(LLMConfig(), client=client).classify("log")
    assert not result.ok
    assert "BadRequestError" in result.error


def test_connection_errors_propagate():
    error = APIConnectionError(request=httpx.Request("POST", "http://localhost:11434/v1/chat/completions"))
    client = FakeClient([error])
    with pytest.raises(APIConnectionError):
        LLMClassifier(LLMConfig(), client=client).classify("log")


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("CI_TRIAGE_BASE_URL", "http://gpu-box:8000/v1")
    monkeypatch.setenv("CI_TRIAGE_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("CI_TRIAGE_EXTRA_BODY", '{"seed": 7}')
    config = LLMConfig.from_env(model="override")
    assert config.base_url == "http://gpu-box:8000/v1"
    assert config.model == "override"
    assert config.extra_body == {"seed": 7}


@pytest.mark.parametrize(
    "extra_body, sent",
    [
        ({}, {"reasoning_effort": "none"}),
        ({"seed": 7}, {"reasoning_effort": "none", "seed": 7}),
        ({"reasoning_effort": "low"}, {"reasoning_effort": "low"}),
        ({"reasoning_effort": None}, None),
    ],
)
def test_thinking_is_off_unless_extra_body_overrides_it(extra_body, sent):
    client = FakeClient([reply(json.dumps(VALID))])
    LLMClassifier(LLMConfig(extra_body=extra_body), client=client).classify("log")
    assert client.calls[0].get("extra_body") == sent


def test_default_reasoning_effort_is_dropped_when_server_rejects_it():
    client = FakeClient([bad_request("unknown field: reasoning_effort"), reply(json.dumps(VALID)), reply(json.dumps(VALID))])
    classifier = LLMClassifier(LLMConfig(), client=client)
    assert classifier.classify("log").ok and classifier.classify("log").ok
    assert "extra_body" not in client.calls[1] and "extra_body" not in client.calls[2]
    assert classifier.response_format_mode == "json_schema"


def test_explicit_reasoning_effort_is_not_dropped():
    client = FakeClient([bad_request("invalid reasoning_effort")])
    result = LLMClassifier(LLMConfig(extra_body={"reasoning_effort": "low"}), client=client).classify("log")
    assert not result.ok and "BadRequestError" in result.error


def test_token_limit_is_reported():
    client = FakeClient([reply("", finish_reason="length"), reply("", finish_reason="length")])
    result = LLMClassifier(LLMConfig(), client=client).classify("log")
    assert not result.ok
    assert "600-token output limit" in result.error


def test_retry_reason_survives_a_successful_retry():
    client = FakeClient([reply("", finish_reason="length"), reply(json.dumps(VALID))])
    result = LLMClassifier(LLMConfig(), client=client).classify("log")
    assert result.ok and result.attempts == 2 and result.error == ""
    assert "600-token output limit" in result.retry_reason
