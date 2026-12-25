import pytest

from ci_triage.collect import collect, is_noise_job, rerun_outcomes, suggest_label
from ci_triage.dataset import load_jsonl
from ci_triage.github import GitHubError

PYTEST_FAIL = "##[group]Run pytest\nE       assert 1 == 2\nFAILED tests/a.py::test_a\n##[error]Process completed with exit code 1."
DISK_FULL = "##[group]Run docker build .\nERROR: failed to write: No space left on device\n##[error]Process completed with exit code 1."
RACE = "##[group]Run go test\nWARNING: DATA RACE\n--- FAIL: TestPool (2.00s)\n##[error]Process completed with exit code 1."


class FakeGitHub:
    def __init__(self):
        self.runs = [
            {"id": 1, "run_attempt": 2, "conclusion": "success", "name": "CI", "head_sha": "a1", "event": "pull_request"},
            {"id": 2, "run_attempt": 2, "conclusion": "failure", "name": "CI", "head_sha": "b2", "event": "push"},
            {"id": 3, "run_attempt": 1, "conclusion": "failure", "name": "CI", "head_sha": "c3", "event": "push"},
            {"id": 4, "run_attempt": 1, "conclusion": "success", "name": "CI", "head_sha": "d4", "event": "push"},
        ]
        self.jobs = {
            (1, 1): [{"id": 11, "name": "test (3.12)", "conclusion": "failure"},
                     {"id": 12, "name": "build", "conclusion": "failure"},
                     {"id": 13, "name": "lint", "conclusion": "success"}],
            (1, 2): [{"id": 14, "name": "test (3.12)", "conclusion": "success"},
                     {"id": 15, "name": "build", "conclusion": "success"}],
            (2, 1): [{"id": 21, "name": "test (3.12)", "conclusion": "failure"}],
            (2, 2): [{"id": 22, "name": "test (3.12)", "conclusion": "failure"}],
            (3, 1): [{"id": 31, "name": "test (3.12)", "conclusion": "failure"},
                     {"id": 32, "name": "e2e", "conclusion": "failure"}],
        }
        self.logs = {11: RACE, 12: DISK_FULL, 21: PYTEST_FAIL, 31: PYTEST_FAIL, 32: None}
        self.log_calls = 0

    def list_runs(self, repo, page=1):
        return self.runs if page == 1 else []

    def attempt_jobs(self, repo, run_id, attempt):
        return self.jobs.get((run_id, attempt), [])

    def job_log(self, repo, job_id):
        self.log_calls += 1
        return self.logs.get(job_id)


def _jobs(**conclusions):
    return [{"name": name, "conclusion": conclusion} for name, conclusion in conclusions.items()]


def test_rerun_outcomes_match_by_name():
    first = _jobs(a="failure", b="success", c="failure", d="failure")
    second = _jobs(a="success", c="cancelled", d="failure")
    assert [(n, job["name"], outcome) for n, job, outcome in rerun_outcomes([first, second])] == [
        (1, "a", "success"), (1, "d", "failure")]


def test_rerun_outcomes_use_every_later_attempt_and_keep_one_record_per_job():
    attempts = [_jobs(a="failure"), _jobs(a="failure", b="failure"), _jobs(a="success", b="failure")]
    assert [(n, job["name"], outcome) for n, job, outcome in rerun_outcomes(attempts)] == [
        (1, "a", "success"), (2, "b", "failure")]


def test_suggest_label():
    assert suggest_label("failure", "anything") == ("real", "rerun")
    assert suggest_label("success", "No space left on device") == ("infra", "rerun")
    assert suggest_label("success", "assert 1 == 2") == ("flaky", "rerun")
    assert suggest_label(None, "WARNING: DATA RACE") == ("flaky", "rules")


def test_collect_writes_records_and_logs(tmp_path):
    gh = FakeGitHub()
    stats = collect(gh, "acme/shop", tmp_path, max_runs=10, unlabeled=5)
    records = {r["job_id"]: r for r in load_jsonl(tmp_path / "dataset.jsonl")}

    assert set(records) == {11, 12, 21, 31}
    assert records[11]["label"] == "flaky" and records[11]["rerun_outcome"] == "success"
    assert records[12]["label"] == "infra" and records[12]["label_source"] == "rerun"
    assert records[21]["label"] == "real" and records[21]["rerun_outcome"] == "failure"
    assert records[31]["label_source"] == "rules" and records[31]["rerun_outcome"] is None
    assert records[11]["split"] in ("train", "eval")
    assert (tmp_path / records[11]["log_path"]).read_text() == RACE
    assert stats.passed_on_rerun == 2 and stats.failed_on_rerun == 1
    assert stats.unlabeled == 1 and stats.logs_missing == 1

    # A second run adds nothing and skips downloading logs it already has.
    calls_before = gh.log_calls
    again = collect(gh, "acme/shop", tmp_path, max_runs=10, unlabeled=5)
    assert again.records_added == 0
    assert len(load_jsonl(tmp_path / "dataset.jsonl")) == 4
    assert gh.log_calls - calls_before == 1  # only the job whose log is missing


@pytest.mark.parametrize(
    "name", ["CI passed", "Status Check - Keycloak CI", "Dependabot", "all-green", "All checks passed", "ci-success", "all required jobs passed", "conclusion"]
)
def test_noise_jobs(name):
    assert is_noise_job(name)


@pytest.mark.parametrize(
    "name",
    ["test (3.12)", "build", "MyPy providers checks", "CI image checks / Static checks", "External links check", "Status API tests", ""],
)
def test_ordinary_jobs_are_not_noise(name):
    assert not is_noise_job(name)


def test_collect_skips_noise_jobs_without_downloading_logs(tmp_path):
    gh = FakeGitHub()
    gh.runs = [gh.runs[2]]
    gh.jobs[(3, 1)] = [{"id": 31, "name": "test", "conclusion": "failure"},
                       {"id": 33, "name": "CI passed", "conclusion": "failure"}]
    stats = collect(gh, "acme/shop", tmp_path, unlabeled=5)
    assert [r["job_id"] for r in load_jsonl(tmp_path / "dataset.jsonl")] == [31]
    assert stats.skipped_noise == 1 and gh.log_calls == 1


def test_collect_caps_unlabeled_failures_per_run_across_invocations(tmp_path):
    gh = FakeGitHub()
    gh.runs = [gh.runs[2]]
    gh.jobs[(3, 1)] = [{"id": i, "name": f"test {i}", "conclusion": "failure"} for i in range(40, 45)]
    gh.logs = {i: PYTEST_FAIL for i in range(40, 45)}
    assert collect(gh, "acme/shop", tmp_path, unlabeled=9, max_per_run=2).records_added == 2
    again = collect(gh, "acme/shop", tmp_path, unlabeled=9, max_per_run=2)
    assert again.records_added == 0 and again.skipped_run_cap == 3


def _failing_jobs(gh, bad_runs, status):
    original = gh.attempt_jobs

    def attempt_jobs(repo, run_id, attempt):
        if run_id in bad_runs:
            raise GitHubError("boom", status)
        return original(repo, run_id, attempt)

    gh.attempt_jobs = attempt_jobs


def test_collect_skips_a_run_github_cannot_serve(tmp_path):
    gh = FakeGitHub()
    _failing_jobs(gh, {1}, 502)
    stats = collect(gh, "acme/shop", tmp_path, unlabeled=5)
    assert {r["job_id"] for r in load_jsonl(tmp_path / "dataset.jsonl")} == {21, 31}
    assert stats.github_errors == 1


def test_collect_stops_on_auth_errors_and_outages(tmp_path):
    gh = FakeGitHub()
    _failing_jobs(gh, {1}, 401)
    with pytest.raises(GitHubError):
        collect(gh, "acme/shop", tmp_path)

    gh = FakeGitHub()
    gh.runs = [{"id": i, "run_attempt": 2} for i in range(100, 110)]
    _failing_jobs(gh, set(range(100, 110)), 503)
    with pytest.raises(GitHubError):
        collect(gh, "acme/shop", tmp_path)


def test_collect_caps_rerun_failures_from_one_run(tmp_path):
    gh = FakeGitHub()
    gh.runs = [gh.runs[0]]
    gh.jobs[(1, 1)] = [{"id": i, "name": f"image {i}", "conclusion": "failure"} for i in range(50, 60)]
    gh.jobs[(1, 2)] = [{"id": i + 20, "name": f"image {i}", "conclusion": "success"} for i in range(50, 60)]
    gh.logs = {i: DISK_FULL for i in range(50, 60)}
    stats = collect(gh, "acme/shop", tmp_path)
    assert stats.records_added == 3 and stats.skipped_run_cap == 7 and gh.log_calls == 3
