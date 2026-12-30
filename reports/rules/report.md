# CI triage eval

- **classifier:** regex rules
- **dataset:** data/dataset.jsonl
- **split:** eval
- **3-class labels from:** human

| Metric | Value |
|---|---|
| Jobs evaluated | 121 |
| Valid JSON verdicts | 100.0% |
| 3-class accuracy (119 labeled) | 49.6% |
| 3-class macro-F1 | 40.9% |
| Retry decision accuracy (55 reruns) | 36.4% |
| Retry precision (auto-reruns that would pass) | 85.7% |
| Retry recall (passing reruns caught) | 26.7% |
| Latency p50 / p95 | 1 ms / 2 ms |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| flaky | 100.0% | 25.8% | 41.0% | 31 |
| real | 44.2% | 100.0% | 61.3% | 46 |
| infra | 71.4% | 11.9% | 20.4% | 42 |

## Confusion matrix (rows = truth)

| | flaky | real | infra | invalid |
|---|---|---|---|---|
| **flaky** | 8 | 21 | 2 | 0 |
| **real** | 0 | 46 | 0 | 0 |
| **infra** | 0 | 37 | 5 | 0 |
