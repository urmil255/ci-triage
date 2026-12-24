from ci_triage.collect import collect, silver_pairs, suggest_label
from ci_triage.dataset import load_jsonl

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


def test_silver_pairs_match_by_name():
    prev = [{"name": "a", "conclusion": "failure"}, {"name": "b", "conclusion": "success"},
            {"name": "c", "conclusion": "failure"}]
    nxt = [{"name": "a", "conclusion": "success"}, {"name": "c", "conclusion": "cancelled"}]
    pairs = silver_pairs(prev, nxt)
    assert [(job["name"], outcome) for job, outcome in pairs] == [("a", "success")]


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
