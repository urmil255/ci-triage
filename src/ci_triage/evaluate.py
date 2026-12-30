"""Run a classifier over a dataset and score it.

Two kinds of ground truth, reported separately:
  * 3-class accuracy on human labels (flaky / real / infra).
  * Retry decision on every job that was actually rerun on the same commit:
    did the verdict (flaky or infra = rerun) match what the rerun did?
    This needs no hand labels and maps to the real product decision.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Optional

from .context import Context
from .dataset import read_log
from .logs import extract_failure, redact
from .metrics import accuracy, binary_scores, confusion_matrix, macro_f1, per_class, percentile
from .schema import CATEGORIES, RETRY_CATEGORIES


def predict_record(record: dict, classifier, base_dir: str | Path) -> dict:
    excerpt = extract_failure(read_log(record, base_dir))
    result = classifier.classify(
        redact(excerpt.text),
        repo=record.get("repo", ""),
        job=record.get("job_name", ""),
        step=excerpt.step,
        context=Context.from_dict(record.get("context")),
    )
    triage = result.triage
    return {
        "id": record["id"],
        "gold": record.get("label"),
        "label_source": record.get("label_source"),
        "rerun_outcome": record.get("rerun_outcome"),
        "pred": triage.category if triage else None,
        "confidence": triage.confidence if triage else None,
        "triage": triage.ordered_dict() if triage else None,
        "latency_ms": round(result.latency_ms, 1),
        "attempts": result.attempts,
        "error": result.error,
        "retry_reason": result.retry_reason,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "excerpt_chars": len(excerpt.text),
    }


def run_eval(
    records: list[dict],
    classifier,
    base_dir: str | Path,
    *,
    concurrency: int = 1,
    on_result: Optional[Callable[[dict], None]] = None,
) -> list[dict]:
    results: list[dict] = []

    def keep(prediction: dict) -> None:
        results.append(prediction)
        if on_result:
            on_result(prediction)

    if concurrency <= 1:
        for record in records:
            keep(predict_record(record, classifier, base_dir))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for prediction in pool.map(lambda r: predict_record(r, classifier, base_dir), records):
                keep(prediction)
    return results


def compute_metrics(
    predictions: list[dict],
    *,
    label_sources: Iterable[str] = ("human",),
    price_in: Optional[float] = None,
    price_out: Optional[float] = None,
) -> dict:
    sources = set(label_sources)
    labeled = [p for p in predictions if p.get("gold") in CATEGORIES and p.get("label_source") in sources]
    golds = [p["gold"] for p in labeled]
    preds = [p.get("pred") for p in labeled]
    class_scores = per_class(golds, preds, CATEGORIES)

    reran = [p for p in predictions if p.get("rerun_outcome") in ("success", "failure")]
    retry = (
        binary_scores(
            [p["rerun_outcome"] == "success" for p in reran],
            [p.get("pred") in RETRY_CATEGORIES for p in reran],
        )
        if reran
        else None
    )

    latencies = [p.get("latency_ms") for p in predictions]
    prompt_tokens = [p["prompt_tokens"] for p in predictions if p.get("prompt_tokens") is not None]
    completion_tokens = [p["completion_tokens"] for p in predictions if p.get("completion_tokens") is not None]
    avg_in = sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else None
    avg_out = sum(completion_tokens) / len(completion_tokens) if completion_tokens else None
    cost = None
    if price_in is not None and price_out is not None and avg_in is not None and avg_out is not None:
        cost = (avg_in * price_in + avg_out * price_out) / 1_000_000 * 1000

    n = len(predictions)
    known_latencies = [v for v in latencies if v is not None]
    return {
        "n": n,
        "n_labeled": len(labeled),
        "label_sources": sorted(sources),
        "valid_rate": sum(1 for p in predictions if p.get("pred")) / n if n else 0.0,
        "accuracy": accuracy(golds, preds) if labeled else None,
        "macro_f1": macro_f1(class_scores) if labeled else None,
        "per_class": class_scores,
        "confusion": confusion_matrix(golds, preds, CATEGORIES),
        "retry_decision": retry,
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "mean": sum(known_latencies) / len(known_latencies) if known_latencies else None,
        },
        "avg_prompt_tokens": avg_in,
        "avg_completion_tokens": avg_out,
        "cost_per_1k_jobs_usd": cost,
    }


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _ms(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:,.0f} ms"


def render_report(metrics: dict, *, config: dict) -> str:
    lines = ["# CI triage eval", ""]
    lines += [f"- **{key}:** {value}" for key, value in config.items()]
    lines += [
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Jobs evaluated | {metrics['n']} |",
        f"| Valid JSON verdicts | {_pct(metrics['valid_rate'])} |",
        f"| 3-class accuracy ({metrics['n_labeled']} labeled) | {_pct(metrics['accuracy'])} |",
        f"| 3-class macro-F1 | {_pct(metrics['macro_f1'])} |",
    ]
    retry = metrics.get("retry_decision")
    if retry:
        lines += [
            f"| Retry decision accuracy ({retry['n']} reruns) | {_pct(retry['accuracy'])} |",
            f"| Retry precision (auto-reruns that would pass) | {_pct(retry['precision'])} |",
            f"| Retry recall (passing reruns caught) | {_pct(retry['recall'])} |",
        ]
    latency = metrics["latency_ms"]
    lines.append(f"| Latency p50 / p95 | {_ms(latency['p50'])} / {_ms(latency['p95'])} |")
    if metrics.get("avg_prompt_tokens") is not None:
        lines.append(
            f"| Avg tokens in / out | {metrics['avg_prompt_tokens']:,.0f} / {metrics['avg_completion_tokens']:,.0f} |"
        )
    if metrics.get("cost_per_1k_jobs_usd") is not None:
        lines.append(f"| Cost per 1,000 jobs | ${metrics['cost_per_1k_jobs_usd']:,.2f} |")

    if metrics["n_labeled"]:
        lines += ["", "## Per class", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for label, s in metrics["per_class"].items():
            lines.append(f"| {label} | {_pct(s['precision'])} | {_pct(s['recall'])} | {_pct(s['f1'])} | {s['support']} |")
        columns = list(next(iter(metrics["confusion"].values())).keys())
        lines += ["", "## Confusion matrix (rows = truth)", "", "| | " + " | ".join(columns) + " |"]
        lines.append("|---" * (len(columns) + 1) + "|")
        for gold, row in metrics["confusion"].items():
            lines.append(f"| **{gold}** | " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines) + "\n"
