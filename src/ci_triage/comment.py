"""Render the PR comment.

Model output comes from logs that a fork PR can control, so every
model-written field is escaped: no links, no @-mentions, no HTML.
"""

from __future__ import annotations

import html

from .context import recurring

MARKER = "<!-- ci-triage -->"

VERDICTS = {"flaky": "🔁 Flaky", "infra": "🛠️ Infra", "real": "❌ Real failure"}
MEANING = {
    "flaky": "a rerun will probably pass",
    "infra": "the CI environment failed, not the code",
    "real": "needs a code or test fix",
}


def _one_line(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _safe(text: str, limit: int = 500) -> str:
    text = html.escape(_one_line(text, limit), quote=False)
    return text.replace("@", "@&#8203;").replace("[", "\\[").replace("]", "\\]")


def _cell(text: str, limit: int) -> str:
    return _safe(text, limit).replace("|", "\\|")


def _code(text: str, limit: int) -> str:
    text = _one_line(text, limit).replace("`", "'").replace("|", "\\|")
    return f"`{text}`" if text else "—"


def render_comment(items: list[dict], *, model: str, run_url: str = "", skipped: int = 0) -> str:
    """items: dicts with job_name, job_url and result (a TriageResult)."""
    lines = [MARKER, "### CI triage", ""]
    if not items:
        lines.append("No failed jobs with downloadable logs were found in this run.")
    else:
        lines += ["| Job | Verdict | Confidence | Key error |", "|---|---|---|---|"]
        for item in items:
            name = _cell(item["job_name"], 60)
            job = f"[{name}]({item['job_url']})" if item.get("job_url") else name
            triage = item["result"].triage
            if triage:
                lines.append(
                    f"| {job} | {VERDICTS[triage.category]} | {triage.confidence:.0%} | "
                    f"{_code(triage.error_signature, 100)} |"
                )
            else:
                lines.append(f"| {job} | ⚠️ Not classified | — | {_cell(item['result'].error or 'unknown error', 100)} |")
        lines.append("")
        for item in items:
            triage = item["result"].triage
            if not triage:
                continue
            lines += [
                f"<details><summary><b>{html.escape(_one_line(item['job_name'], 80))}</b>: "
                f"{MEANING[triage.category]}</summary>",
                "",
                _safe(triage.summary),
                "",
                f"**Next step:** {_safe(triage.suggested_action)}",
            ]
            what, hits = recurring(item.get("context"))
            if hits:
                lines.append(
                    f"**Seen before:** the same {what} also failed in {len(hits)} of the last "
                    f"{item['context'].runs_checked} failed runs checked on other branches."
                )
            if triage.failing_test:
                lines.append(f"**Failing test:** {_code(triage.failing_test, 160)}")
            lines += ["", "</details>", ""]
    if skipped:
        lines.append(f"_{skipped} more failed job(s) not triaged._")
    run_link = f" · [workflow run]({run_url})" if run_url else ""
    lines.append(
        f"<sub>ci-triage · `{_one_line(model, 80)}` (open-weight model on the CI runner; logs stay in CI) · "
        f"verdicts are suggestions{run_link}</sub>"
    )
    return "\n".join(lines) + "\n"
