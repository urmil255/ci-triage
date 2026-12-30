"""Check the model's advice against facts before showing it.

A small model often points at the test file, because that is the file the log
names, even when the bug is in the code under test. It can also name a file
that exists nowhere. Both are checked here with plain code.
"""

from __future__ import annotations

import re
from typing import Optional

from .context import Context
from .schema import Triage

_FILE = re.compile(
    r"[\w./\\@+-]*[\w-]\.(?:py|pyi|js|jsx|ts|tsx|mjs|java|kt|kts|go|rs|rb|cs|c|cc|cpp|h|hpp|scala|swift|php"
    r"|sh|ya?ml|toml|json|xml|gradle|lock|sql|md|adoc|properties)\b"
)
_TEST_WORD = re.compile(r"(?:^|[/\\_.-])(?:tests?|specs?|testsuite|testing|__tests__)(?:[/\\_.-]|$)", re.I)
_TEST_CLASS = re.compile(r"(?:Tests?|IT|TestCase|Spec)\.\w+$")


def _name(path: str) -> str:
    return re.split(r"[/\\]", path)[-1]


def files_in(text: str) -> list[str]:
    return list(dict.fromkeys(_FILE.findall(text)))


def is_test_file(path: str) -> bool:
    return bool(_TEST_WORD.search(path) or _TEST_CLASS.search(path))


def _stem(path: str) -> str:
    stem = _name(path).rsplit(".", 1)[0].lower()
    return re.sub(r"^test_|_test$|\.(?:test|spec)$|tests?$", "", stem)


def likely_files(triage: Triage, excerpt: str, context: Optional[Context], limit: int = 2) -> list[str]:
    """Changed files that this failure points to, best first. Empty if nothing links them."""
    changed = (context.changed_files if context else None) or []
    in_log = {_name(f).lower() for f in files_in(excerpt)}
    about = {_stem(f) for f in files_in(f"{triage.failing_test} {triage.error_signature}")}
    words = f"{triage.failing_test} {triage.error_signature}".lower()
    scored = []
    for position, path in enumerate(changed):
        stem = _stem(path)
        score = 0
        if len(stem) >= 4 and (stem in about or stem in words):
            score += 2
        if _name(path).lower() in in_log:
            score += 2
        if score and not is_test_file(path):
            score += 1
        if score:
            scored.append((-score, position, path))
    source_only = [p for p in changed if not is_test_file(p)]
    if not scored and len(source_only) == 1:
        return source_only
    return [path for _, _, path in sorted(scored)[:limit]]


def check_advice(triage: Triage, excerpt: str, context: Optional[Context]) -> Triage:
    """Replace advice that names a file nobody can vouch for, or only the test."""
    named = files_in(triage.suggested_action)
    if not named or triage.category != "real":
        return triage
    changed = (context.changed_files if context else None) or []
    known = {_name(f).lower() for f in [*files_in(excerpt), *changed]}
    invented = [f for f in named if _name(f).lower() not in known]
    changed_names = {_name(f).lower() for f in changed}
    only_unchanged_tests = bool(changed) and all(
        is_test_file(f) and _name(f).lower() not in changed_names for f in named
    )
    if not invented and not only_unchanged_tests:
        return triage

    targets = likely_files(triage, excerpt, context)
    where = triage.failing_test or triage.error_signature
    if targets:
        action = f"Check your change to {' and '.join(targets)}"
        action += f"; {where} is where it failed." if where else "."
    elif changed:
        action = f"Check the files you changed; {where} is where it failed." if where else "Check the files you changed."
    else:
        action = f"Check the code that {where} exercises." if where else "Read the first error in the log and fix the cause."
    return triage.model_copy(update={"suggested_action": action})
