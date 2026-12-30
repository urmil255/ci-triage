"""A regex baseline. Any model has to beat this to be worth running."""

from __future__ import annotations

import re
import time
from typing import Optional

from .context import Context
from .logs import find_failing_test, first_error_line
from .result import TriageResult
from .schema import Triage

INFRA_PATTERNS = [
    r"No space left on device",
    r"The runner has received a shutdown signal",
    r"lost communication with the server",
    r"The hosted runner encountered an error",
    r"exit code 137\b",
    r"\bOOMKilled\b",
    r"Could not resolve host",
    r"Temporary failure in name resolution",
    r"TLS handshake timeout",
    r"\bECONNRESET\b",
    r"\bsocket hang up\b",
    r"Connection reset by peer",
    r"\b(?:429 Too Many Requests|502 Bad Gateway|503 Service Unavailable|504 Gateway Time-?out)\b",
    r"\btoomanyrequests\b",
    r"API rate limit exceeded",
    r"The operation was canceled",
    r"Error response from daemon",
    r"unable to access 'https?://",
]

FLAKY_PATTERNS = [
    r"WARNING: DATA RACE",
    r"race detected during execution of test",
    r"\btimed out\b",
    r"\bTimeoutError\b",
    r"deadline exceeded",
    r"\bETIMEDOUT\b",
    r"Exceeded timeout of \d+",
    r"Address already in use",
    r"StaleElementReferenceException",
    r"\bflaky\b",
]

_INFRA = re.compile("|".join(f"(?:{p})" for p in INFRA_PATTERNS), re.I)
_FLAKY = re.compile("|".join(f"(?:{p})" for p in FLAKY_PATTERNS), re.I)


def match_infra(text: str) -> str:
    match = _INFRA.search(text)
    return match.group(0) if match else ""


def match_flaky(text: str) -> str:
    match = _FLAKY.search(text)
    return match.group(0) if match else ""


def classify_text(text: str) -> Triage:
    signature = first_error_line(text)
    test = find_failing_test(text)
    hit = match_infra(text)
    if hit:
        return Triage(
            category="infra",
            confidence=0.6,
            error_signature=signature or hit,
            failing_test=test,
            summary=f"The log matches an infrastructure pattern ('{hit}').",
            suggested_action="Rerun the job; if it repeats, check the runner, registry or network.",
        )
    hit = match_flaky(text)
    if hit:
        return Triage(
            category="flaky",
            confidence=0.5,
            error_signature=signature or hit,
            failing_test=test,
            summary=f"The log matches a nondeterminism pattern ('{hit}').",
            suggested_action="Rerun once; if it passes, mark the test as flaky and open an issue.",
        )
    return Triage(
        category="real",
        confidence=0.4,
        error_signature=signature,
        failing_test=test,
        summary="No infra or flaky pattern matched, so this is treated as a real failure.",
        suggested_action="Read the first error above and fix the code or the test.",
    )


class RulesClassifier:
    name = "regex rules"
    model_name = "regex rules"

    def classify(
        self, excerpt: str, *, repo: str = "", job: str = "", step: str = "", context: Optional[Context] = None
    ) -> TriageResult:
        start = time.perf_counter()
        triage = classify_text(excerpt)
        return TriageResult(triage=triage, latency_ms=(time.perf_counter() - start) * 1000)
