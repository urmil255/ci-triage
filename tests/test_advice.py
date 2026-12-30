from ci_triage.advice import check_advice, is_test_file, likely_files
from ci_triage.context import Context
from ci_triage.schema import Triage

EXCERPT = "tests/test_metrics.py:10: AssertionError\nFAILED tests/test_metrics.py::test_percentile - assert 30 == 25"


def triage(action, category="real"):
    return Triage(category=category, failing_test="tests/test_metrics.py::test_percentile", suggested_action=action)


def test_advice_that_names_only_the_test_points_to_the_changed_file():
    context = Context(changed_files=["README.md", "src/app/metrics.py"])
    fixed = check_advice(triage("Review the percentile logic in test_metrics.py."), EXCERPT, context)
    assert "src/app/metrics.py" in fixed.suggested_action
    assert "test_percentile is where it failed" in fixed.suggested_action


def test_a_test_changed_by_the_pull_request_may_be_the_culprit():
    context = Context(changed_files=["tests/test_metrics.py", "src/app/metrics.py"])
    original = triage("Fix the expected value in test_metrics.py.")
    assert check_advice(original, EXCERPT, context) == original


def test_invented_files_are_removed():
    fixed = check_advice(triage("Fix the bug in billing_engine.py."), EXCERPT, None)
    assert "billing_engine.py" not in fixed.suggested_action and "test_percentile" in fixed.suggested_action


def test_good_advice_is_kept():
    context = Context(changed_files=["src/app/metrics.py"])
    for action in ("Fix percentile() in metrics.py.", "Restore interpolation."):
        assert check_advice(triage(action), EXCERPT, context).suggested_action == action
    assert check_advice(triage("Rerun test_metrics.py.", "flaky"), EXCERPT, context).suggested_action == "Rerun test_metrics.py."


def test_unrelated_changes_are_not_blamed():
    context = Context(changed_files=["src/app/login.py", "src/app/cache.py"])
    assert likely_files(triage(""), EXCERPT, context) == []


def test_is_test_file():
    assert all(map(is_test_file, ["tests/test_a.py", "src/test/java/FooTest.java", "a.spec.ts", "crates/x/tests/it/main.rs"]))
    assert not any(map(is_test_file, ["src/metrics.py", "src/latest.py", "src/contest/a.go"]))
