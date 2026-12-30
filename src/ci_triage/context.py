"""Facts from GitHub that the failed job's own log can't show.

Two of them help separate a broken change from an unreliable test:
  * history: did the same test (or the same error) fail recently in runs of
    other branches? One log can't tell a flaky test from a broken one.
  * changed files: what the commit touched, so the advice can name the right
    file and not just the test that caught the problem.

Only runs that had already failed when this job did are used, so a stored
context holds nothing a live run could not have known.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from .github import GitHubError
from .logs import clean_lines, drop_script_echo, failing_tests, is_verdict_line

MAX_RUNS = 8  # earlier failed runs to look at
MAX_LOGS = 6  # logs to download from them
MAX_FILES = 300
SHOWN_FILES = 12
MIN_BRANCHES = 2

_VARIABLE = re.compile(r"0x[0-9a-f]+|\b[0-9a-f]{8,}\b|\d+", re.I)
_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[\\/][\w.@+-]+){2,}[\\/]?")
# Lines that every failure of a tool prints, or that running applications log:
# finding one of them in two runs doesn't mean the runs failed the same way.
_GENERIC = re.compile(
    r"exit code|test run failed|test result: FAILED|there (?:are|were) (?:test )?failures|build failure|BUILD FAILED"
    r"|re-run maven|\[Help|for more information|after correcting|see dump files|failed to execute goal|tests run:"
    r"|could not compile|warnings are denied|generated \d+ warnings?|to rerun pass|traceback \(most recent"
    r"|exception in thread|^caused by:|no files were found|lifecycle\w*exception|mojo\w*exception|<!doctype"
    r"|^\W*(?:\w*error|\w*exception|fail(?:ed|ure)?)\W*$"
    r"|^\W*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}",
    re.I,
)


@dataclass
class Context:
    changed_files: Optional[list[str]] = None  # None: unknown, []: nothing changed (scheduled run)
    runs_checked: Optional[int] = None  # None: history was not available
    logs_checked: int = 0
    same_test: list[dict] = field(default_factory=list)  # {"test", "branch", "run_id"}
    same_error: list[dict] = field(default_factory=list)  # {"error", "branch", "run_id"}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> Optional["Context"]:
        return cls(**data) if data else None


def fingerprint(line: str) -> str:
    """An error line without the parts that differ between two runs of the same failure."""
    line = _PATH.sub("<path>", line.replace("##[error]", ""))
    return " ".join(_VARIABLE.sub("N", line).split())[:160]


def fingerprints(raw: str) -> set[str]:
    """The failures a log reports, in a form that can be compared with another log."""
    lines = clean_lines(drop_script_echo(raw))
    return {
        fp
        for line in lines
        if is_verdict_line(line) and not _GENERIC.search(line) and len(fp := fingerprint(line)) >= 20
    }


def base_job_name(name: str) -> str:
    """'Tests (ubuntu, 3.12)' and 'Tests (windows, 3.13)' are the same job for history."""
    return re.split(r"\s+[-(/]|\d", name, maxsplit=1)[0].strip().lower() or name.lower()


def changed_files(gh, repo: str, run: dict) -> Optional[list[str]]:
    sha, event = run.get("head_sha", ""), run.get("event", "")
    if event in ("schedule", "workflow_dispatch"):
        return []
    try:
        if event == "push":
            return gh.commit_files(repo, sha)[:MAX_FILES]
        base = gh.pr_base(repo, run) or gh.default_branch(repo)
        # Empty means the branch was merged since, not that nothing changed.
        return gh.compare_files(repo, base, sha)[:MAX_FILES] or None
    except GitHubError:
        return None


def build_context(gh, repo: str, run: dict, job: dict, log: str) -> Context:
    """Look up what changed and whether this failure was seen on other branches.

    Never raises for a GitHub problem: a verdict without context beats none.
    """
    context = Context(changed_files=changed_files(gh, repo, run))
    tests = set(failing_tests(log))
    errors = fingerprints(log)
    before = job.get("completed_at") or run.get("created_at") or ""
    try:
        earlier = gh.failed_runs_before(repo, run["workflow_id"], run["created_at"])
    except (GitHubError, KeyError):
        return context

    branch = (run.get("head_repository") or {}).get("full_name"), run.get("head_branch")
    same_place = run.get("event") in ("schedule", "push", "merge_group")
    runs = []
    for other in earlier:
        other_branch = (other.get("head_repository") or {}).get("full_name"), other.get("head_branch")
        # A repeat on the same pull request says nothing about flakiness.
        if other["id"] == run["id"] or (other_branch == branch and not same_place):
            continue
        runs.append(other)
        if len(runs) == MAX_RUNS:
            break

    context.runs_checked = 0
    wanted = base_job_name(job.get("name", ""))
    for other in runs:
        if context.logs_checked >= MAX_LOGS:
            break
        try:
            jobs = gh.attempt_jobs(repo, other["id"], int(other.get("run_attempt") or 1))
        except GitHubError:
            continue
        context.runs_checked += 1
        related = [
            j
            for j in jobs
            if j.get("conclusion") == "failure"
            and base_job_name(j.get("name", "")) == wanted
            and (not before or (j.get("completed_at") or "") < before)
        ]
        related.sort(key=lambda j: j.get("name") != job.get("name"))  # the identical job first
        for other_job in related[:2]:
            if context.logs_checked >= MAX_LOGS:
                break
            try:
                other_log = gh.job_log(repo, other_job["id"])
            except GitHubError:
                continue
            if other_log is None:
                continue
            context.logs_checked += 1
            where = {"branch": other.get("head_branch") or "", "run_id": other["id"]}
            shared = sorted(tests & set(failing_tests(other_log)))
            if shared:
                context.same_test.append({"test": shared[0], **where})
                break
            shared = sorted(errors & fingerprints(other_log), key=len, reverse=True)
            if shared:
                context.same_error.append({"error": shared[0], **where})
                break
    return context


def recurring(context: Optional[Context]) -> tuple[str, list[dict]]:
    """("test" or "error", hits) when the failure was seen on at least two other branches.

    One branch isn't enough: it is often related work with the same bug.
    """
    if context:
        for what, hits in (("test", context.same_test), ("error", context.same_error)):
            if len({h["branch"] for h in hits}) >= MIN_BRANCHES:
                return what, hits
    return "", []


def _file_names(text: str) -> set[str]:
    return {name.lower() for name in re.findall(r"[\w-]+\.[A-Za-z]{1,5}\b", text)}


def render_context(context: Optional[Context], excerpt: str = "") -> str:
    """Plain sentences for the prompt. A 4B model reads these better than JSON."""
    if context is None:
        return ""
    lines = []
    files = context.changed_files
    if files is not None and not files:
        lines.append("Changed files: none, this run was not started by a code change.")
    elif files:
        named = _file_names(excerpt)
        # Files that the log mentions come first: they are the likeliest cause.
        ranked = sorted(files, key=lambda f: f.rsplit("/", 1)[-1].lower() not in named)
        more = f" (and {len(files) - SHOWN_FILES} more)" if len(files) > SHOWN_FILES else ""
        lines.append(f"Changed files: {', '.join(ranked[:SHOWN_FILES])}{more}")
    if context.runs_checked:
        looked = f"{context.runs_checked} earlier failed runs on other branches"
        what, hits = recurring(context)
        if hits:
            branches = len({h["branch"] for h in hits})
            lines.append(
                f"History: the same {what} also failed in {len(hits)} of {looked} "
                f"({branches} different branches): {hits[0][what]}"
            )
        elif not context.same_test and not context.same_error and context.logs_checked:
            lines.append(f"History: this failure was not seen in {looked}.")
    return "\n".join(lines)


def prompt_safe(text: str) -> str:
    """Branch and file names come from pull requests, so they are untrusted too."""
    return re.sub(r"[\x00-\x09\x0b-\x1f]", " ", text).replace("<", "‹").replace(">", "›")

