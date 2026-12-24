import pytest

from ci_triage.evaluate import compute_metrics, render_report
from ci_triage.metrics import accuracy, binary_scores, confusion_matrix, macro_f1, per_class, percentile

LABELS = ("flaky", "real", "infra")


def test_percentile_interpolates():
    assert percentile([10, 20, 30, 40], 50) == pytest.approx(25)
    assert percentile([5], 95) == 5
    assert percentile([], 50) is None
    assert percentile([None, 3, 1], 100) == 3


def test_per_class_and_macro_f1():
    golds = ["real", "real", "flaky", "infra"]
    preds = ["real", "flaky", "flaky", None]
    scores = per_class(golds, preds, LABELS)
    assert scores["real"]["precision"] == 1.0 and scores["real"]["recall"] == 0.5
    assert scores["flaky"]["precision"] == 0.5 and scores["flaky"]["recall"] == 1.0
    assert scores["infra"]["f1"] == 0.0
    assert macro_f1(scores) == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert accuracy(golds, preds) == 0.5


def test_confusion_matrix_counts_invalid():
    matrix = confusion_matrix(["real", "infra"], ["real", None], LABELS)
    assert matrix["real"]["real"] == 1
    assert matrix["infra"]["invalid"] == 1


def test_binary_scores():
    scores = binary_scores([True, True, False, False], [True, False, True, False])
    assert scores == {"n": 4, "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "positives": 2}


def test_compute_metrics_separates_human_labels_from_reruns():
    predictions = [
        {"gold": "real", "label_source": "human", "rerun_outcome": "failure", "pred": "real",
         "latency_ms": 100, "prompt_tokens": 1000, "completion_tokens": 100},
        {"gold": "flaky", "label_source": "rerun", "rerun_outcome": "success", "pred": "infra",
         "latency_ms": 300, "prompt_tokens": 3000, "completion_tokens": 100},
        {"gold": "flaky", "label_source": "human", "rerun_outcome": None, "pred": None,
         "latency_ms": 200, "prompt_tokens": None, "completion_tokens": None},
    ]
    metrics = compute_metrics(predictions, price_in=1.0, price_out=4.0)
    assert metrics["n"] == 3 and metrics["n_labeled"] == 2
    assert metrics["accuracy"] == 0.5
    assert metrics["valid_rate"] == pytest.approx(2 / 3)
    # Both reruns were called correctly: real -> no retry, infra -> retry and it passed.
    assert metrics["retry_decision"]["accuracy"] == 1.0
    assert metrics["latency_ms"]["p50"] == 200
    # avg 2000 in, 100 out -> (2000*1 + 100*4) / 1e6 * 1000
    assert metrics["cost_per_1k_jobs_usd"] == pytest.approx(2.4)
    report = render_report(metrics, config={"classifier": "test"})
    assert "Retry decision accuracy (2 reruns)" in report
    assert "| **real** |" in report


def test_compute_metrics_without_human_labels():
    metrics = compute_metrics([{"gold": "flaky", "label_source": "rerun", "rerun_outcome": "success",
                                "pred": "flaky", "latency_ms": 5}])
    assert metrics["n_labeled"] == 0 and metrics["accuracy"] is None
    assert "n/a" in render_report(metrics, config={})
