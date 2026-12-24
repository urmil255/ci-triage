"""Small, dependency-free metrics so the numbers in the README are easy to audit."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

INVALID = "invalid"


def percentile(values: Iterable[Optional[float]], pct: float) -> Optional[float]:
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    k = (len(data) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return data[lo]
    return data[lo] + (data[hi] - data[lo]) * (k - lo)


def accuracy(golds: Sequence[str], preds: Sequence[Optional[str]]) -> float:
    if not golds:
        return 0.0
    return sum(1 for g, p in zip(golds, preds) if g == p) / len(golds)


def confusion_matrix(golds: Sequence[str], preds: Sequence[Optional[str]], labels: Sequence[str]) -> dict:
    """Rows are gold labels; columns are predictions plus 'invalid' for unparseable replies."""
    columns = list(labels) + [INVALID]
    matrix = {g: {c: 0 for c in columns} for g in labels}
    for g, p in zip(golds, preds):
        if g in matrix:
            matrix[g][p if p in labels else INVALID] += 1
    return matrix


def per_class(golds: Sequence[str], preds: Sequence[Optional[str]], labels: Sequence[str]) -> dict:
    out = {}
    for label in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn, "predicted": tp + fp}
    return out


def macro_f1(per_class_scores: dict) -> float:
    """Mean F1 over classes that appear in the gold labels or the predictions."""
    scores = [s["f1"] for s in per_class_scores.values() if s["support"] or s["predicted"]]
    return sum(scores) / len(scores) if scores else 0.0


def binary_scores(golds: Sequence[bool], preds: Sequence[bool]) -> dict:
    tp = sum(1 for g, p in zip(golds, preds) if g and p)
    fp = sum(1 for g, p in zip(golds, preds) if not g and p)
    fn = sum(1 for g, p in zip(golds, preds) if g and not p)
    n = len(golds)
    return {
        "n": n,
        "accuracy": sum(1 for g, p in zip(golds, preds) if g == p) / n if n else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "positives": tp + fn,
    }
