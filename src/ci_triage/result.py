from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .schema import Triage


@dataclass
class TriageResult:
    """A verdict plus what it cost to get it."""

    triage: Optional[Triage]
    latency_ms: float
    attempts: int = 1
    raw: str = ""
    error: str = ""
    retry_reason: str = ""  # why the previous attempt was rejected, if there was one
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    @property
    def ok(self) -> bool:
        return self.triage is not None
