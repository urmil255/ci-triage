"""Build a labeled dataset from public GitHub Actions history.

The trick: when someone reruns a failed job on the *same commit*, the rerun
outcome is a free label.
  * failed, then passed on rerun  -> nondeterministic (flaky, or infra)
  * failed, then failed again     -> deterministic (almost always a real failure)
These are silver labels: good enough to train on and to score the retry
decision, but hand-check the eval split before trusting 3-class numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .dataset import append_jsonl, load_jsonl, split_for
from .logs import extract_failure
from .rules import classify_text, match_infra

MAX_LOG_CHARS = 5_000_000


@dataclass
class CollectStats:
    runs_scanned: int = 0
    rerun_runs: int = 0
    records_added: int = 0
    passed_on_rerun: int = 0
    failed_on_rerun: int = 0
    unlabeled: int = 0
    logs_missing: int = 0


def silver_pairs(prev_jobs: list[dict], next_jobs: list[dict]) -> list[tuple[dict, str]]:
    """Failed jobs in one attempt, matched by name to the same job in the next attempt."""
    later_by_name = {job.get("name"): job for job in next_jobs}
    pairs = []
    for job in prev_jobs:
        if job.get("conclusion") != "failure":
            continue
        later = later_by_name.get(job.get("name"))
        if later and later.get("conclusion") in ("success", "failure"):
            pairs.append((job, later["conclusion"]))
    return pairs


def suggest_label(rerun_outcome: Optional[str], excerpt_text: str) -> tuple[str, str]:
    """Return (label, label_source)."""
    if rerun_outcome == "failure":
        return "real", "rerun"
    if rerun_outcome == "success":
        return ("infra" if match_infra(excerpt_text) else "flaky"), "rerun"
    return classify_text(excerpt_text).category, "rules"


def collect(
    gh,
    repo: str,
    out_dir: str | Path,
    *,
    max_runs: int = 200,
    max_pages: int = 10,
    unlabeled: int = 0,
    eval_pct: int = 20,
    progress: Optional[Callable[[str], None]] = None,
) -> CollectStats:
    say = progress or (lambda _message: None)
    out_dir = Path(out_dir)
    dataset_path = out_dir / "dataset.jsonl"
    logs_rel = Path("logs") / repo.replace("/", "__")
    (out_dir / logs_rel).mkdir(parents=True, exist_ok=True)
    seen = {record["id"] for record in load_jsonl(dataset_path)}
    stats = CollectStats()

    def add(run: dict, attempt: int, job: dict, outcome: Optional[str]) -> None:
        record_id = f"{repo}#{job['id']}"
        if record_id in seen:
            return
        log = gh.job_log(repo, job["id"])
        if log is None:  # logs expire (90 days by default)
            stats.logs_missing += 1
            return
        if len(log) > MAX_LOG_CHARS:
            log = log[-MAX_LOG_CHARS:]
        rel_path = logs_rel / f"{job['id']}.log"
        (out_dir / rel_path).write_text(log, encoding="utf-8")
        label, source = suggest_label(outcome, extract_failure(log).text)
        append_jsonl(
            dataset_path,
            [
                {
                    "id": record_id,
                    "repo": repo,
                    "run_id": run["id"],
                    "attempt": attempt,
                    "job_id": job["id"],
                    "job_name": job.get("name", ""),
                    "workflow": run.get("name", ""),
                    "head_sha": run.get("head_sha", ""),
                    "event": run.get("event", ""),
                    "job_url": job.get("html_url", ""),
                    "rerun_outcome": outcome,
                    "label": label,
                    "label_source": source,
                    "split": split_for(repo, run["id"], eval_pct),
                    "log_path": rel_path.as_posix(),
                }
            ],
        )
        seen.add(record_id)
        stats.records_added += 1
        if outcome == "success":
            stats.passed_on_rerun += 1
        elif outcome == "failure":
            stats.failed_on_rerun += 1
        else:
            stats.unlabeled += 1
        say(f"  + {job.get('name', '?')}  [{label} via {source}]")

    for page in range(1, max_pages + 1):
        runs = gh.list_runs(repo, page=page)
        if not runs:
            break
        for run in runs:
            stats.runs_scanned += 1
            attempts = int(run.get("run_attempt") or 1)
            if attempts >= 2 and stats.rerun_runs < max_runs:
                stats.rerun_runs += 1
                say(f"run {run['id']}: {attempts} attempts")
                jobs = {k: gh.attempt_jobs(repo, run["id"], k) for k in range(1, attempts + 1)}
                for k in range(1, attempts):
                    for job, outcome in silver_pairs(jobs[k], jobs[k + 1]):
                        add(run, k, job, outcome)
            elif attempts == 1 and run.get("conclusion") == "failure" and stats.unlabeled < unlabeled:
                for job in gh.attempt_jobs(repo, run["id"], 1):
                    if job.get("conclusion") == "failure" and stats.unlabeled < unlabeled:
                        add(run, 1, job, None)
        if stats.rerun_runs >= max_runs and stats.unlabeled >= unlabeled:
            break
    return stats
