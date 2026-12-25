"""Build a labeled dataset from public GitHub Actions history.

The trick: when someone reruns a failed job on the *same commit*, the rerun
outcome is a free label.
  * failed, then passed on rerun  -> nondeterministic (flaky, or infra)
  * failed, then failed again     -> deterministic (almost always a real failure)
These are silver labels: good enough to train on and to score the retry
decision, but hand-check the eval split before trusting 3-class numbers.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .dataset import append_jsonl, load_jsonl, split_for
from .github import GitHubError
from .logs import extract_failure
from .rules import classify_text, match_infra

MAX_LOG_CHARS = 5_000_000
MAX_CONSECUTIVE_ERRORS = 5  # GitHub is down, not just struggling with one run

# Jobs whose log can't explain a failure: gates that only report that another
# job failed, and Dependabot's own update jobs.
_NOISE_JOB = re.compile(
    r"(?:dependabot|conclusion"
    r"|status[ _-]checks?(?:\s*[-:(].*)?"
    r"|(?:ci|all|tests?|build|required)(?:[ _-](?:required|checks?|jobs?|tests?)){0,2}"
    r"[ _-](?:passed|green|success(?:ful)?))",
    re.I,
)


def is_noise_job(name: str) -> bool:
    return bool(_NOISE_JOB.fullmatch(name.strip()))


@dataclass
class CollectStats:
    runs_scanned: int = 0
    rerun_runs: int = 0
    records_added: int = 0
    passed_on_rerun: int = 0
    failed_on_rerun: int = 0
    unlabeled: int = 0
    logs_missing: int = 0
    skipped_noise: int = 0
    skipped_run_cap: int = 0
    github_errors: int = 0


def rerun_outcomes(attempts: list[list[dict]]) -> list[tuple[int, dict, str]]:
    """One (attempt, job, outcome) per job that failed and was rerun on the same commit.

    The outcome covers every later attempt, not just the next one: a job that
    fails twice and then passes is nondeterministic, so it is a "success".
    """
    found = []
    done: set[str] = set()
    for number, jobs in enumerate(attempts, 1):
        for job in jobs:
            name = job.get("name")
            if job.get("conclusion") != "failure" or name in done:
                continue
            done.add(name)
            later = {j.get("conclusion") for jobs_after in attempts[number:] for j in jobs_after if j.get("name") == name}
            if "success" in later:
                found.append((number, job, "success"))
            elif "failure" in later:
                found.append((number, job, "failure"))
    return found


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
    max_per_run: int = 3,
    eval_pct: int = 20,
    progress: Optional[Callable[[str], None]] = None,
) -> CollectStats:
    say = progress or (lambda _message: None)
    out_dir = Path(out_dir)
    dataset_path = out_dir / "dataset.jsonl"
    logs_rel = Path("logs") / repo.replace("/", "__")
    (out_dir / logs_rel).mkdir(parents=True, exist_ok=True)
    existing = load_jsonl(dataset_path)
    seen = {record["id"] for record in existing}
    # Jobs that fail together usually share a cause (one outage can fail a whole
    # build matrix), so cap how many come from one run.
    per_run = Counter(r["run_id"] for r in existing if r.get("repo") == repo)
    stats = CollectStats()

    def add(run: dict, attempt: int, job: dict, outcome: Optional[str]) -> None:
        record_id = f"{repo}#{job['id']}"
        if record_id in seen:
            return
        if is_noise_job(job.get("name") or ""):
            stats.skipped_noise += 1
            return
        if per_run[run["id"]] >= max_per_run:
            stats.skipped_run_cap += 1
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
        per_run[run["id"]] += 1
        stats.records_added += 1
        if outcome == "success":
            stats.passed_on_rerun += 1
        elif outcome == "failure":
            stats.failed_on_rerun += 1
        else:
            stats.unlabeled += 1
        say(f"  + {job.get('name', '?')}  [{label} via {source}]")

    def scan(run: dict) -> bool:
        """Collect one run. Returns False if it needed no GitHub request."""
        attempts = int(run.get("run_attempt") or 1)
        if attempts >= 2 and stats.rerun_runs < max_runs:
            stats.rerun_runs += 1
            say(f"run {run['id']}: {attempts} attempts")
            jobs = [gh.attempt_jobs(repo, run["id"], k) for k in range(1, attempts + 1)]
            for number, job, outcome in rerun_outcomes(jobs):
                add(run, number, job, outcome)
            return True
        if attempts == 1 and run.get("conclusion") == "failure" and stats.unlabeled < unlabeled:
            for job in gh.attempt_jobs(repo, run["id"], 1):
                if job.get("conclusion") == "failure" and stats.unlabeled < unlabeled:
                    add(run, 1, job, None)
            return True
        return False

    consecutive_errors = 0

    def skip(what: str, exc: GitHubError) -> None:
        """Move past one failed item, unless every request would fail (bad token, outage)."""
        nonlocal consecutive_errors
        consecutive_errors += 1
        if not exc.transient or consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            raise exc
        stats.github_errors += 1
        say(f"  ! skipped {what}: {str(exc)[:160]}")

    for page in range(1, max_pages + 1):
        if page % 10 == 0:
            say(f"page {page}/{max_pages}: {stats.records_added} logs saved so far")
        try:
            runs = gh.list_runs(repo, page=page)
        except GitHubError as exc:
            skip(f"page {page}", exc)
            continue
        if not runs:
            break
        for run in runs:
            stats.runs_scanned += 1
            try:
                if scan(run):
                    consecutive_errors = 0
            except GitHubError as exc:
                skip(f"run {run['id']}", exc)
        if stats.rerun_runs >= max_runs and stats.unlabeled >= unlabeled:
            break
    return stats
