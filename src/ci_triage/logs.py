"""Turn a raw GitHub Actions job log into a short excerpt a small model can read.

A failed job log is often thousands of lines of install output with the cause
buried near the end. We keep a window of lines around every error-looking line
plus the tail of the log, merge overlapping windows, and fit the result into a
character budget (about 3k tokens by default) so it suits an 8B-class model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_TIMESTAMP = re.compile(r"^\ufeff?\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z ?")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_GROUP = re.compile(r"^##\[group\](.*)$")
_ENDGROUP = "##[endgroup]"
_SCRIPT_LINE = "\x1b[36;1m"  # the runner echoes each step's script in this colour
_GENERIC_EXIT = re.compile(r"Process completed with exit code \d+", re.I)

ERROR_PATTERN = re.compile(
    r"##\[error\]"
    r"|Traceback \(most recent call last\)"
    r"|\b(?:FAILED|FAIL|FAILURE|ERROR)\b"
    r"|\b\w*(?:Error|Exception)\b(?::|\s*$)"
    r"|^E\s{2,}\S"  # pytest assertion detail lines
    r"|\bpanic:"
    r"|npm (?:ERR!|error)"
    r"|\berror(?:\[E\d+\])?:"
    r"|\berror TS\d+"
    r"|exit code [1-9]\d*"
    r"|\bfatal:"
    r"|\.{3,}\s*Failed\s*$"  # pre-commit / prek: "mypy.........Failed"
)

# Lines that can contain an error word without reporting a failure, such as the
# passing test "test error::internal_error ... ok".
_NOT_AN_ERROR = re.compile(
    r"^\s*test .+ \.\.\. (?:ok|ignored)\b"  # cargo test
    r"|^\s*(?:PASS|SKIP)\s+\["  # cargo nextest
    r"|^\s*--- (?:PASS|SKIP):"  # go test
    r"|::\S.*\s(?:PASSED|SKIPPED|XFAIL)\b"  # pytest -v
    r"|^\s*(?:\d{4}-\d{2}-\d{2}[T ]\S+\s+)?(?:TRACE|DEBUG)\s"
)

_TEST_PATTERNS = [
    re.compile(r"FAILED\s+(\S+::\S+)"),  # pytest
    re.compile(r"--- FAIL:\s+(\S+)"),  # go test
    re.compile(r"^\s*(\S+ > .+?) FAILED\s*$", re.M),  # gradle
    re.compile(r"\[ERROR\]\s+(\S+)\s+(?:--\s+)?Time elapsed.*?<<<\s*(?:FAILURE|ERROR)!"),  # maven
    re.compile(r"^test (\S+) \.\.\. FAILED", re.M),  # cargo test
    re.compile(r"^\s*●\s+(?!Console\b)(.+?)\s*$", re.M),  # jest
]

_SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[REDACTED PRIVATE KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "[REDACTED]"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{16,}"), r"\1[REDACTED]"),
    (
        re.compile(r"(?i)\b((?:password|passwd|secret|token|api[_-]?key)\s*[=:]\s*)(?!\[REDACTED)[^\s'\"]+"),
        r"\1[REDACTED]",
    ),
]

_SEP = "\n...\n"
_MAX_LINE = 500
_TRUNCATED = "...[truncated]...\n"


@dataclass
class LogExcerpt:
    text: str
    step: str = ""
    error_lines: list[str] = field(default_factory=list)
    total_lines: int = 0
    truncated: bool = False


# What a build or test tool prints when it reports the failure itself.
_VERDICT = re.compile(
    r"^##\[error\](?!Process completed|Exception in thread)"
    r"|<<<\s*(?:FAILURE|ERROR)!"
    r"|^\[ERROR\]\s+(?:Failed to execute goal|COMPILATION ERROR|Run \d+:|/\S+:\[\d+)"
    r"|^\[ERROR\]\s+\S*(?:Test|IT)\S*[.:]\S+"
    r"|^FAILED \S+::|^E\s{2,}\S|--- FAIL:|\.{3,}\s*Failed\s*$"
    r"|^test \S+ \.\.\. FAILED|^\s*(?:FAIL|TIMEOUT)\s+\[|panicked at"
    r"|^(?:error|fatal)(?:\[[\w:]+\])?: |^Error: |^curl: |npm (?:ERR!|error)"
)
# A line logged by a running application. Tests that expect an error print many
# of these and still pass.
_APP_LOG = re.compile(r"^\W*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\S*\s+\[?(?:ERROR|WARN(?:ING)?|INFO|SEVERE)\b|^\s*Caused by:|^##\[error\]Exception in thread")


def is_verdict_line(line: str) -> bool:
    """The build or test tool itself reports the failure here."""
    return bool(_VERDICT.search(line)) and is_error_line(line)


def _weight(line: str) -> int:
    if _VERDICT.search(line):
        return 2
    return 0 if _APP_LOG.search(line) else 1


def _pick(anchors: list[int], lines: list[str], limit: int) -> list[int]:
    """The most telling error lines: strongest first, and the first and last of each strength."""
    if len(anchors) <= limit:
        return anchors
    chosen: list[int] = []
    for weight in (2, 1, 0):
        same = [i for i in anchors if _weight(lines[i]) == weight]
        room = limit - len(chosen)
        if len(same) > room:
            head = min(5, room)
            same = same[:head] + (same[-(room - head):] if room > head else [])
        chosen += same
        if len(chosen) >= limit:
            break
    return sorted(chosen)


def is_error_line(line: str) -> bool:
    return bool(ERROR_PATTERN.search(line)) and not _NOT_AN_ERROR.search(line)


def clean_lines(raw: str) -> list[str]:
    """Strip GitHub's per-line timestamps and ANSI colour codes."""
    return [_TIMESTAMP.sub("", _ANSI.sub("", line)).rstrip() for line in raw.splitlines()]


def drop_script_echo(raw: str) -> str:
    """Remove the script source GitHub prints at the top of every `run:` step.

    It is code, not output: a line like `echo "::error::..."` there says nothing
    about whether that branch ran. Only coloured lines inside a "Run" header are
    dropped, so coloured output from the tools themselves is kept.
    """
    kept = []
    in_header = False
    for line in raw.splitlines():
        body = _TIMESTAMP.sub("", line)
        if body.startswith("##[group]Run "):
            in_header = True
        elif in_header and (body.startswith("shell: ") or body.startswith(_ENDGROUP)):
            in_header = False
        elif in_header and body.startswith(_SCRIPT_LINE):
            continue
        kept.append(line)
    return "\n".join(kept)


def extract_failure(
    raw: str,
    *,
    context: int = 12,
    tail: int = 40,
    max_chars: int = 12_000,
    max_anchors: int = 30,
) -> LogExcerpt:
    total_lines = len(raw.splitlines())
    lines = clean_lines(drop_script_echo(raw))
    n = len(lines)

    steps: list[str] = []
    current = ""
    for line in lines:
        match = _GROUP.match(line)
        if match:
            current = match.group(1).strip()
        steps.append(current)

    anchors = [i for i, line in enumerate(lines) if is_error_line(line)]
    anchors = _pick(anchors, lines, max_anchors)

    ranges = [(max(0, i - context), min(n, i + context + 1)) for i in anchors]
    if n:
        ranges.append((max(0, n - tail), n))

    segments, weights = [], []
    for start, end in _merge(ranges):
        body = [shown for shown in (_display(line) for line in lines[start:end]) if shown is not None]
        if body:
            segments.append("\n".join(body))
            weights.append(max((_weight(lines[i]) for i in anchors if start <= i < end), default=1))

    segments, weights, cut = _cap(segments, weights, max_chars)
    text, truncated = _fit(segments, max_chars, weights)
    truncated = truncated or cut
    error_lines = _dedupe(lines[i].strip() for i in anchors if lines[i].strip())[-20:]
    return LogExcerpt(
        text=text,
        step=_failing_step(lines, steps, anchors),
        error_lines=error_lines,
        total_lines=total_lines,
        truncated=truncated,
    )


def find_failing_test(text: str) -> str:
    for pattern in _TEST_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()[:200]
    return ""


_ALL_TESTS = [
    re.compile(r"^FAILED\s+(\S+::\S+)", re.M),  # pytest summary
    re.compile(r"--- FAIL:\s+(\S+)"),  # go test
    re.compile(r"^\s*(\S+ > .+?) FAILED\s*$", re.M),  # gradle
    re.compile(r"^\[ERROR\]\s+(\S+)\s+(?:--\s+)?Time elapsed.*?<<<\s*(?:FAILURE|ERROR)!", re.M),  # maven
    re.compile(r"^test (\S+) \.\.\. FAILED", re.M),  # cargo test
    re.compile(r"^\s*(?:FAIL|TIMEOUT)\s+\[[^\]]*\]\s+(?:\([^)]*\)\s+)?(\S+ \S+)\s*$", re.M),  # cargo nextest
]


def failing_tests(raw: str) -> list[str]:
    """Every failing test named anywhere in a raw log, in order."""
    text = "\n".join(clean_lines(drop_script_echo(raw)))
    return _dedupe(match.group(1).strip()[:200] for pattern in _ALL_TESTS for match in pattern.finditer(text))


def first_error_line(text: str) -> str:
    """The first specific error in the text, skipping 'Process completed with exit code 1'."""
    generic = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or not is_error_line(stripped):
            continue
        if _GENERIC_EXIT.search(stripped):
            generic = generic or stripped
            continue
        return stripped[:200]
    return generic[:200]


def redact(text: str) -> str:
    """Mask common token formats before a log leaves the machine.

    GitHub already masks registered secrets as ***; this catches the rest
    (tokens printed by tools, keys in config dumps). It is a safety net, not a
    guarantee.
    """
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _display(line: str) -> str | None:
    if line == _ENDGROUP:
        return None
    match = _GROUP.match(line)
    if match:
        return f"▶ {match.group(1).strip()}"
    for marker, label in (("##[error]", "[error] "), ("##[warning]", "[warning] ")):
        if line.startswith(marker):
            return label + line[len(marker):]
    return line


def _failing_step(lines: list[str], steps: list[str], anchors: list[int]) -> str:
    for i in anchors:
        if lines[i].startswith("##[error]"):
            return steps[i]
    if anchors:
        return steps[anchors[0]]
    return steps[-1] if steps else ""


def _merge(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _cap(segments: list[str], weights: list[int], max_chars: int) -> tuple[list[str], list[int], bool]:
    """Shorten oversized windows when the excerpt is over budget.

    Many failures close together merge into one window that can fill the whole
    budget. Its start holds the first failure, so that part is kept.
    """
    if sum(map(len, segments)) + len(_SEP) * max(0, len(segments) - 1) <= max_chars:
        return segments, weights, False
    limit = max_chars * 2 // 5
    out, out_weights, cut = [], [], False
    for i, (segment, weight) in enumerate(zip(segments, weights)):
        lines = [line if len(line) <= _MAX_LINE else line[:_MAX_LINE] + "…" for line in segment.split("\n")]
        segment = "\n".join(lines)
        if len(segment) > limit:
            cut = True
            head = segment[:limit].rsplit("\n", 1)[0]
            if i == len(segments) - 1:  # the end of the log matters as well
                out += [head, segment[-(max_chars // 4):].split("\n", 1)[-1]]
                out_weights += [weight, 1]
                continue
            segment = head
        out.append(segment)
        out_weights.append(weight)
    return out, out_weights, cut


def _tail(text: str, k: int) -> str:
    return text[-k:] if k > 0 else ""


def _fit(segments: list[str], max_chars: int, weights: list[int] | None = None) -> tuple[str, bool]:
    """Drop the least telling windows first, from the front of the middle; the tail always stays."""
    segs = list(segments)
    weights = list(weights or [1] * len(segs))
    truncated = False

    def size() -> int:
        return sum(map(len, segs)) + len(_SEP) * max(0, len(segs) - 1)

    while len(segs) > 2 and size() > max_chars:
        # The first window is often the root cause, so it goes only if others are stronger.
        droppable = range(0 if weights[0] < max(weights) else 1, len(segs) - 1)
        drop = min(droppable, key=lambda i: (weights[i], i))
        segs.pop(drop)
        weights.pop(drop)
        truncated = True

    text = _SEP.join(segs)
    if len(text) <= max_chars:
        return text, truncated

    if len(segs) == 2:
        first = segs[0][: max_chars // 3]
        budget = max_chars - len(first) - len(_SEP) - len(_TRUNCATED)
        if budget > 0:
            return first + _SEP + _TRUNCATED + _tail(segs[1], budget), True
    return _TRUNCATED + _tail(text, max_chars - len(_TRUNCATED)), True


def _dedupe(items) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
