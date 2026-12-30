import json
from pathlib import Path

from ci_triage.cli import main
from ci_triage.dataset import load_jsonl, write_jsonl

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_triage_rules_json(capsys):
    code = main(["triage", str(EXAMPLES / "pytest_assertion.log"), "--backend", "rules", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["triage"]["category"] == "real"
    assert out["triage"]["failing_test"] == "tests/test_cart.py::test_cart_total_with_coupon"
    assert out["step"] == "Run pytest -q"


def test_triage_rules_human_readable(capsys):
    assert main(["triage", str(EXAMPLES / "go_test_race.log"), "--backend", "rules"]) == 0
    out = capsys.readouterr().out
    assert "Verdict:    flaky" in out
    assert "TestWorkerPool_DrainsQueue" in out


def _dataset(tmp_path):
    records = [
        {"id": "o/r#1", "repo": "o/r", "job_name": "test", "split": "eval", "label": "real",
         "label_source": "human", "rerun_outcome": "failure",
         "log": (EXAMPLES / "pytest_assertion.log").read_text()},
        {"id": "o/r#2", "repo": "o/r", "job_name": "build", "split": "train", "label": "infra",
         "label_source": "rerun", "rerun_outcome": "success",
         "log": (EXAMPLES / "npm_registry_reset.log").read_text()},
        {"id": "o/r#3", "repo": "o/r", "job_name": "test", "split": "train", "label": "flaky",
         "label_source": "rerun", "rerun_outcome": "success",
         "log": (EXAMPLES / "go_test_race.log").read_text()},
        {"id": "o/r#4", "repo": "o/r", "job_name": "test", "split": "train", "label": "real",
         "label_source": "rerun", "rerun_outcome": "failure",
         "log": (EXAMPLES / "pytest_assertion.log").read_text()},
    ]
    path = tmp_path / "dataset.jsonl"
    write_jsonl(path, records)
    return path


def test_eval_rules_writes_report(tmp_path, capsys):
    dataset = _dataset(tmp_path)
    out = tmp_path / "reports" / "rules"
    assert main(["eval", str(dataset), "--backend", "rules", "--split", "all", "--out", str(out)]) == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n"] == 4 and metrics["n_labeled"] == 1
    assert metrics["retry_decision"]["accuracy"] == 1.0
    assert len(load_jsonl(out / "predictions.jsonl")) == 4
    assert "# CI triage eval" in (out / "report.md").read_text()


def test_export_sft_uses_gold_category_and_drops_disagreements(tmp_path, capsys):
    dataset = _dataset(tmp_path)
    teacher_dir = tmp_path / "teacher"
    main(["eval", str(dataset), "--backend", "rules", "--split", "train", "--out", str(teacher_dir)])
    capsys.readouterr()

    out = tmp_path / "sft"
    code = main(["export-sft", str(dataset), "--teacher", str(teacher_dir / "predictions.jsonl"), "--out", str(out)])
    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert summary["train"] + summary["valid"] == 3
    rows = load_jsonl(out / "train.jsonl") + load_jsonl(out / "valid.jsonl")
    for row in rows:
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["system", "user", "assistant"]
        target = json.loads(row["messages"][-1]["content"])
        assert list(target)[:4] == ["error_signature", "failing_test", "summary", "category"]


class FakeRunGitHub:
    posted = []

    def __init__(self, token=None, **kwargs):
        pass

    def get_run(self, repo, run_id):
        return {"run_attempt": 2, "head_sha": "abc", "html_url": "https://github.com/o/r/actions/runs/9",
                "workflow_id": 7, "created_at": "2026-01-02T00:00:00Z",
                "pull_requests": [{"number": 42}]}

    def attempt_jobs(self, repo, run_id, attempt):
        assert attempt == 2  # triages the latest attempt
        return [{"id": 1, "name": "test (3.12)", "conclusion": "failure", "html_url": "https://x/job/1"},
                {"id": 2, "name": "lint", "conclusion": "success"},
                {"id": 3, "name": "npm build", "conclusion": "failure", "html_url": "https://x/job/3"}]

    def job_log(self, repo, job_id):
        name = {1: "pytest_assertion.log", 3: "npm_registry_reset.log"}[job_id]
        return (EXAMPLES / name).read_text()

    def pr_base(self, repo, run):
        return "main"

    def compare_files(self, repo, base, head):
        return ["src/cart.py"]

    def failed_runs_before(self, repo, workflow_id, created_at):
        return []

    def upsert_comment(self, repo, number, body, marker):
        FakeRunGitHub.posted.append((number, body))
        return f"https://github.com/{repo}/pull/{number}#issuecomment-1"


def test_gh_comment_posts_one_comment_per_pr(monkeypatch, tmp_path, capsys):
    import ci_triage.github

    monkeypatch.setattr(ci_triage.github, "GitHub", FakeRunGitHub)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    FakeRunGitHub.posted.clear()

    assert main(["gh-comment", "--repo", "o/r", "--run-id", "9", "--backend", "rules"]) == 0
    assert len(FakeRunGitHub.posted) == 1
    number, body = FakeRunGitHub.posted[0]
    assert number == 42
    assert "❌ Real failure" in body and "🛠️ Infra" in body
    assert "lint" not in body
    assert summary.read_text().startswith("<!-- ci-triage -->")


def test_eval_with_no_matching_records(tmp_path, capsys):
    path = tmp_path / "empty.jsonl"
    write_jsonl(path, [])
    assert main(["eval", str(path), "--backend", "rules", "--out", str(tmp_path / "x")]) == 2


def test_context_command_resumes_and_feeds_eval(monkeypatch, tmp_path):
    import ci_triage.github

    class Fake(FakeRunGitHub):
        def get_job(self, repo, job_id):
            return {"id": job_id, "name": "test (3.12)", "completed_at": "2026-01-02T00:10:00Z"}

    monkeypatch.setattr(ci_triage.github, "GitHub", Fake)
    dataset, out = tmp_path / "d.jsonl", tmp_path / "context.jsonl"
    log = (EXAMPLES / "pytest_assertion.log").read_text()
    write_jsonl(dataset, [
        {"id": f"o/r#{i}", "repo": "o/r", "run_id": 9, "job_id": i, "split": "eval", "log": log,
         "label": "real", "label_source": "human"} for i in (1, 2)
    ])
    write_jsonl(out, [{"id": "o/r#1", "context": None}])
    assert main(["context", str(dataset), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["o/r#1", "o/r#2"]
    assert rows[1]["context"]["changed_files"] == ["src/cart.py"]
    assert main(["eval", str(dataset), "--backend", "rules", "--context", str(out), "--out", str(tmp_path / "r")]) == 0
