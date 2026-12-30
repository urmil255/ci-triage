"""ci-triage command line.

  triage      classify one log file
  collect     build a dataset from a public repo's Actions history
  label       hand-label records in the terminal
  context     look up test history and changed files for a dataset
  eval        score a classifier on the dataset
  export-sft  write MLX / chat-format fine-tuning data
  gh-comment  triage a workflow run and comment on its PR (used by the Action)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

from . import __version__
from .dataset import load_jsonl, read_log, write_jsonl
from .logs import extract_failure, redact
from .schema import CATEGORIES, Triage

CONNECTION_HINT = (
    "Can't reach the model server ({where}).\n"
    "  Ollama: brew services start ollama   (or run `ollama serve` in another terminal)\n"
    "  MLX:    mlx_lm.server --model <path> --port 8080, then --base-url http://localhost:8080/v1"
)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("model")
    group.add_argument("--backend", choices=["llm", "rules"], default="llm", help="llm (default) or the regex baseline")
    group.add_argument("--base-url", help="OpenAI-compatible endpoint (default: $CI_TRIAGE_BASE_URL or local Ollama)")
    group.add_argument("--model", help="model name (default: $CI_TRIAGE_MODEL or qwen3.5:9b)")
    group.add_argument("--api-key", help="API key (default: $CI_TRIAGE_API_KEY; local servers ignore it)")
    group.add_argument("--timeout", type=float, help="seconds per request (default 120)")
    group.add_argument("--extra-body", help="JSON of extra request fields for your server, e.g. '{\"seed\": 7}'. "
                       "Thinking is off by default; '{\"reasoning_effort\": \"low\"}' turns it on")


def make_classifier(args: argparse.Namespace):
    if args.backend == "rules":
        from .rules import RulesClassifier

        return RulesClassifier()
    from .llm import LLMClassifier, LLMConfig

    config = LLMConfig.from_env(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        extra_body=json.loads(args.extra_body) if args.extra_body else None,
    )
    return LLMClassifier(config)


def _is_connection_error(exc: BaseException) -> bool:
    return type(exc).__name__ == "APIConnectionError"


# ---------------------------------------------------------------- triage


def cmd_triage(args: argparse.Namespace) -> int:
    raw = sys.stdin.read() if args.log == "-" else Path(args.log).read_text(encoding="utf-8", errors="replace")
    excerpt = extract_failure(raw, max_chars=args.max_chars)
    text = excerpt.text if args.no_redact else redact(excerpt.text)
    classifier = make_classifier(args)
    try:
        result = classifier.classify(text, repo=args.repo or "", job=args.job or "", step=excerpt.step)
    except Exception as exc:
        if _is_connection_error(exc):
            print(CONNECTION_HINT.format(where=classifier.name), file=sys.stderr)
            return 2
        raise

    if args.show_excerpt:
        print(text, file=sys.stderr)
        print("-" * 60, file=sys.stderr)

    if args.json:
        out = {
            "triage": result.triage.ordered_dict() if result.triage else None,
            "step": excerpt.step,
            "latency_ms": round(result.latency_ms, 1),
            "attempts": result.attempts,
            "excerpt_chars": len(text),
            "classifier": classifier.name,
        }
        if result.retry_reason:
            out["retry_reason"] = result.retry_reason
        if not result.triage:
            out["error"] = result.error
        print(json.dumps(out, indent=2))
    elif result.triage:
        t = result.triage
        print(f"Verdict:    {t.category}  (confidence {t.confidence:.2f})")
        print(f"Key error:  {t.error_signature or '-'}")
        print(f"Test:       {t.failing_test or '-'}")
        print(f"Summary:    {t.summary}")
        print(f"Next step:  {t.suggested_action}")
        tries = f"{result.attempts} attempt{'s' if result.attempts != 1 else ''}"
        print(f"\nstep: {excerpt.step or '?'} · {result.latency_ms:,.0f} ms · {tries} · {classifier.name}")
        if result.retry_reason:
            print(f"retried: {result.retry_reason}")
    else:
        print(f"Could not classify after {result.attempts} attempt(s): {result.error}", file=sys.stderr)
    return 0 if result.triage else 1


# ---------------------------------------------------------------- collect


def cmd_collect(args: argparse.Namespace) -> int:
    from .collect import collect
    from .github import GitHub

    if not (args.token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")):
        print("Set GITHUB_TOKEN (e.g. export GITHUB_TOKEN=$(gh auth token)); job logs need an authenticated request.",
              file=sys.stderr)
        return 2
    gh = GitHub(args.token, pause=args.pause)
    stats = collect(
        gh,
        args.repo,
        Path(args.out),
        max_runs=args.max_runs,
        max_pages=args.max_pages,
        unlabeled=args.unlabeled,
        max_per_run=args.max_per_run,
        eval_pct=args.eval_pct,
        progress=lambda message: print(message, file=sys.stderr),
    )
    print(json.dumps(stats.__dict__, indent=2))
    return 0


# ---------------------------------------------------------------- label


def cmd_label(args: argparse.Namespace) -> int:
    path = Path(args.dataset)
    records = load_jsonl(path)
    keys = {"f": "flaky", "r": "real", "i": "infra"}
    todo = [
        r for r in records
        if r.get("label_source") != "human" and (args.split == "all" or r.get("split") == args.split)
    ]
    if not todo:
        print("Nothing left to label.")
        return 0
    print(f"{len(todo)} records to review. Labels save after each answer.")
    done = 0
    for record in todo:
        excerpt = extract_failure(read_log(record, path.parent))
        print("\n" + "=" * 80)
        print(f"{record['id']}   job: {record.get('job_name', '')}   step: {excerpt.step}")
        print(f"rerun: {record.get('rerun_outcome') or 'none'}   suggested: {record.get('label')} ({record.get('label_source')})")
        print(f"url: {record.get('job_url', '')}")
        print("-" * 80)
        print(excerpt.text[-args.show_chars:])
        print("-" * 80)
        answer = None
        while answer is None:
            try:
                reply = input("[f]laky  [r]eal  [i]nfra  Enter = accept suggestion  [s]kip  [q]uit > ").strip().lower()
            except EOFError:
                reply = "q"
            if reply in ("", "s", "q") or reply in keys:
                answer = reply
        if answer == "q":
            break
        if answer == "s":
            continue
        record["label"] = keys.get(answer, record.get("label"))
        record["label_source"] = "human"
        done += 1
        write_jsonl(path, records)
    print(f"\nLabeled {done} record(s).")
    return 0


# ---------------------------------------------------------------- eval


def cmd_context(args: argparse.Namespace) -> int:
    """Append one line per record, so an interrupted run picks up where it stopped."""
    from .context import build_context
    from .dataset import append_jsonl
    from .github import GitHub, GitHubError

    path = Path(args.dataset)
    done = {row["id"] for row in load_jsonl(args.out)}
    records = [
        r for r in load_jsonl(path) if r["id"] not in done and (args.split == "all" or r.get("split") == args.split)
    ]
    gh = GitHub(args.token)
    for number, record in enumerate(records, 1):
        try:
            run = gh.get_run(record["repo"], record["run_id"])
            job = gh.get_job(record["repo"], record["job_id"])
        except GitHubError as exc:
            if exc.status in (401, 403, 429) or exc.transient:
                print(f"Stopped: {exc}\nRun the same command again to continue.", file=sys.stderr)
                return 2
            row = {"id": record["id"], "context": None, "error": str(exc)[:200]}  # deleted or expired run
        else:
            context = build_context(gh, record["repo"], run, job, read_log(record, path.parent))
            row = {"id": record["id"], "context": context.to_dict()}
        append_jsonl(args.out, [row])
        print(f"{number}/{len(records)} {record['id']}", file=sys.stderr)
    return 0


def _contexts(path: str | None) -> dict[str, dict]:
    return {row["id"]: row.get("context") for row in load_jsonl(path)} if path else {}


def _select(records: list[dict], split: str, sources: set[str]) -> list[dict]:
    selected = []
    for r in records:
        if split != "all" and r.get("split") != split:
            continue
        has_label = r.get("label") in CATEGORIES and r.get("label_source") in sources
        has_rerun = r.get("rerun_outcome") in ("success", "failure")
        if has_label or has_rerun:
            selected.append(r)
    return selected


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import compute_metrics, render_report, run_eval

    path = Path(args.dataset)
    sources = {s.strip() for s in args.label_sources.split(",") if s.strip()}
    records = _select(load_jsonl(path), args.split, sources)
    contexts = _contexts(args.context)
    records = [{**r, "context": contexts.get(r["id"])} for r in records]
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("No records with labels or rerun outcomes in that split. Run `collect` (and `label`) first.",
              file=sys.stderr)
        return 2

    classifier = make_classifier(args)
    count = {"done": 0}

    def progress(prediction: dict) -> None:
        count["done"] += 1
        print(f"\r{count['done']}/{len(records)}  last: {prediction.get('pred') or 'invalid'}"
              f"  {prediction.get('latency_ms', 0):,.0f} ms   ", end="", file=sys.stderr)

    try:
        predictions = run_eval(records, classifier, path.parent, concurrency=args.concurrency, on_result=progress)
    except Exception as exc:
        if _is_connection_error(exc):
            print("\n" + CONNECTION_HINT.format(where=classifier.name), file=sys.stderr)
            return 2
        raise
    print(file=sys.stderr)

    metrics = compute_metrics(predictions, label_sources=sources, price_in=args.price_in, price_out=args.price_out)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "predictions.jsonl", predictions)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = render_report(
        metrics,
        config={
            "classifier": classifier.name,
            "dataset": str(path),
            "split": args.split,
            "3-class labels from": ", ".join(sorted(sources)),
        },
    )
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved predictions, metrics and report to {out}/", file=sys.stderr)
    return 0


# ---------------------------------------------------------------- export-sft


def cmd_export_sft(args: argparse.Namespace) -> int:
    from .context import Context, render_context
    from .prompts import build_messages

    path = Path(args.dataset)
    contexts = _contexts(args.context)
    sources = {s.strip() for s in args.label_sources.split(",") if s.strip()}
    teacher = {p["id"]: p for p in load_jsonl(args.teacher)}
    rows, missing, disagreed = [], 0, 0

    for record in load_jsonl(path):
        if args.split != "all" and record.get("split") != args.split:
            continue
        if record.get("label") not in CATEGORIES or record.get("label_source") not in sources:
            continue
        verdict = (teacher.get(record["id"]) or {}).get("triage")
        if not verdict:
            missing += 1
            continue
        # The teacher writes the explanation; the label decides the category.
        # When they disagree the explanation argues for the wrong answer, so
        # drop the example unless asked to keep it.
        if verdict.get("category") != record["label"] and not args.keep_disagreements:
            disagreed += 1
            continue
        target = Triage.model_validate({**verdict, "category": record["label"]}).ordered_dict()
        excerpt = extract_failure(read_log(record, path.parent))
        text = redact(excerpt.text)
        messages = build_messages(
            text,
            repo=record.get("repo", ""),
            job=record.get("job_name", ""),
            step=excerpt.step,
            context=render_context(Context.from_dict(contexts.get(record["id"])), text),
        )
        messages.append({"role": "assistant", "content": json.dumps(target, ensure_ascii=False)})
        rows.append({"messages": messages})

    if len(rows) < 2:
        print(f"Only {len(rows)} usable examples (missing teacher: {missing}, disagreements: {disagreed}).",
              file=sys.stderr)
        return 2
    random.Random(args.seed).shuffle(rows)
    n_valid = max(1, int(len(rows) * args.valid_frac))
    out = Path(args.out)
    write_jsonl(out / "valid.jsonl", rows[:n_valid])
    write_jsonl(out / "train.jsonl", rows[n_valid:])
    print(json.dumps({"train": len(rows) - n_valid, "valid": n_valid, "missing_teacher": missing,
                      "dropped_disagreements": disagreed, "out": str(out)}, indent=2))
    return 0


# ---------------------------------------------------------------- gh-comment


def cmd_gh_comment(args: argparse.Namespace) -> int:
    from .comment import MARKER, render_comment
    from .context import build_context
    from .github import GitHub

    gh = GitHub(args.token)
    run = gh.get_run(args.repo, args.run_id)
    attempt = int(run.get("run_attempt") or 1)
    failed = [j for j in gh.attempt_jobs(args.repo, args.run_id, attempt) if j.get("conclusion") == "failure"]
    classifier = make_classifier(args)

    items = []
    for job in failed[: args.max_jobs]:
        log = gh.job_log(args.repo, job["id"])
        if log is None:
            continue
        excerpt = extract_failure(log)
        try:
            context = None if args.no_context else build_context(gh, args.repo, run, job, log)
            result = classifier.classify(
                redact(excerpt.text), repo=args.repo, job=job.get("name", ""), step=excerpt.step, context=context
            )
        except Exception as exc:
            if _is_connection_error(exc):
                print(CONNECTION_HINT.format(where=classifier.name), file=sys.stderr)
                return 2
            raise
        items.append({"job_name": job.get("name", ""), "job_url": job.get("html_url", ""), "result": result, "context": context})

    body = render_comment(
        items,
        model=getattr(classifier, "model_name", classifier.name),
        run_url=run.get("html_url", ""),
        skipped=max(0, len(failed) - args.max_jobs),
    )
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write(body + "\n")

    prs = [pr["number"] for pr in (run.get("pull_requests") or [])]
    if not prs and run.get("head_sha") and not args.dry_run:
        prs = gh.prs_for_commit(args.repo, run["head_sha"])  # fork PRs aren't listed on the run
    if args.dry_run or not prs:
        print(body)
        return 0
    for number in prs:
        print(gh.upsert_comment(args.repo, number, body, MARKER))
    return 0


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ci-triage", description="Triage failed CI jobs with an open-weight model.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("triage", help="classify one log file")
    p.add_argument("log", help="path to a job log, or - for stdin")
    p.add_argument("--repo", help="owner/name, used as context in the prompt")
    p.add_argument("--job", help="job name, used as context in the prompt")
    p.add_argument("--max-chars", type=int, default=12_000, help="excerpt budget (default 12000)")
    p.add_argument("--no-redact", action="store_true", help="skip secret masking")
    p.add_argument("--show-excerpt", action="store_true", help="print the excerpt the model sees")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    _add_model_args(p)
    p.set_defaults(func=cmd_triage)

    p = sub.add_parser("collect", help="build a dataset from a public repo's Actions history")
    p.add_argument("repo", help="owner/name, e.g. apache/airflow")
    p.add_argument("--out", default="data", help="dataset folder (default data/)")
    p.add_argument("--max-runs", type=int, default=200, help="rerun runs to collect (default 200)")
    p.add_argument("--max-pages", type=int, default=10, help="pages of 100 runs to scan (default 10)")
    p.add_argument("--unlabeled", type=int, default=0, help="also collect N failed jobs that were never rerun")
    p.add_argument("--max-per-run", type=int, default=3, help="failed jobs to keep from one run (default 3)")
    p.add_argument("--eval-pct", type=int, default=20, help="share of runs held out for eval (default 20)")
    p.add_argument("--pause", type=float, default=0.1, help="seconds between API calls")
    p.add_argument("--token", help="GitHub token (default $GITHUB_TOKEN)")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("label", help="hand-label records in the terminal")
    p.add_argument("dataset", help="path to dataset.jsonl")
    p.add_argument("--split", default="eval", choices=["eval", "train", "all"], help="which split (default eval)")
    p.add_argument("--show-chars", type=int, default=4000, help="excerpt characters to show")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("context", help="look up test history and changed files for a dataset")
    p.add_argument("dataset", help="path to dataset.jsonl")
    p.add_argument("--out", required=True, help="JSONL to append to, for eval --context")
    p.add_argument("--split", default="eval", help="which split to look up, or all (default eval)")
    p.add_argument("--token", help="GitHub token (default: $GITHUB_TOKEN or $GH_TOKEN)")
    p.set_defaults(func=cmd_context)

    p = sub.add_parser("eval", help="score a classifier on the dataset")
    p.add_argument("dataset", help="path to dataset.jsonl")
    p.add_argument("--out", required=True, help="folder for predictions.jsonl, metrics.json and report.md")
    p.add_argument("--split", default="eval", choices=["eval", "train", "all"], help="default eval")
    p.add_argument("--label-sources", default="human", help="label sources for 3-class scores (default human)")
    p.add_argument("--context", help="JSONL of GitHub facts per record (id, context); leave out to use the log alone")
    p.add_argument("--limit", type=int, help="only the first N records")
    p.add_argument("--concurrency", type=int, default=1, help="parallel requests (useful for remote servers)")
    p.add_argument("--price-in", type=float, help="USD per 1M input tokens, to estimate cost")
    p.add_argument("--price-out", type=float, help="USD per 1M output tokens, to estimate cost")
    _add_model_args(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("export-sft", help="write chat-format fine-tuning data (train.jsonl, valid.jsonl)")
    p.add_argument("dataset", help="path to dataset.jsonl")
    p.add_argument("--teacher", required=True, help="predictions.jsonl from an eval run of a stronger model")
    p.add_argument("--out", default="finetune/data", help="output folder (default finetune/data)")
    p.add_argument("--split", default="train", choices=["eval", "train", "all"], help="default train")
    p.add_argument("--label-sources", default="human,rerun", help="which labels to train on (default human,rerun)")
    p.add_argument("--context", help="the same --context file the teacher run used, so both see the same prompt")
    p.add_argument("--valid-frac", type=float, default=0.1, help="share held out for validation loss")
    p.add_argument("--keep-disagreements", action="store_true", help="keep examples where teacher and label differ")
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(func=cmd_export_sft)

    p = sub.add_parser("gh-comment", help="triage a workflow run and comment on its PR")
    p.add_argument("--repo", required=True, help="owner/name")
    p.add_argument("--run-id", required=True, help="workflow run id")
    p.add_argument("--max-jobs", type=int, default=5, help="triage at most N failed jobs (default 5)")
    p.add_argument("--dry-run", action="store_true", help="print the comment instead of posting it")
    p.add_argument("--no-context", action="store_true", help="skip the history and changed-file lookups")
    p.add_argument("--token", help="GitHub token (default $GITHUB_TOKEN)")
    _add_model_args(p)
    p.set_defaults(func=cmd_gh_comment)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
