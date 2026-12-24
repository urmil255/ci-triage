from pathlib import Path

import pytest

from ci_triage.logs import extract_failure
from ci_triage.rules import RulesClassifier

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.mark.parametrize(
    "name, expected",
    [
        ("pytest_assertion.log", "real"),
        ("npm_registry_reset.log", "infra"),
        ("go_test_race.log", "flaky"),
    ],
)
def test_rules_on_examples(name, expected):
    excerpt = extract_failure((EXAMPLES / name).read_text())
    result = RulesClassifier().classify(excerpt.text)
    assert result.ok
    assert result.triage.category == expected


def test_rules_infra_beats_flaky():
    text = "connect ETIMEDOUT\nError: No space left on device"
    assert RulesClassifier().classify(text).triage.category == "infra"
