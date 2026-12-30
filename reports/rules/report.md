# CI triage eval

- **classifier:** regex rules
- **dataset:** data/dataset.jsonl
- **split:** eval
- **3-class labels from:** human

| Metric | Value |
|---|---|
| Jobs evaluated | 121 |
| Valid JSON verdicts | 100.0% |
| 3-class accuracy (119 labeled) | 52.1% |
| 3-class macro-F1 | 45.7% |
| Retry decision accuracy (55 reruns) | 43.6% |
| Retry precision (auto-reruns that would pass) | 88.9% |
| Retry recall (passing reruns caught) | 35.6% |
| Latency p50 / p95 | 1 ms / 2 ms |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| flaky | 92.3% | 38.7% | 54.5% | 31 |
| real | 45.5% | 97.8% | 62.1% | 46 |
| infra | 71.4% | 11.9% | 20.4% | 42 |

## Confusion matrix (rows = truth)

| | flaky | real | infra | invalid |
|---|---|---|---|---|
| **flaky** | 12 | 17 | 2 | 0 |
| **real** | 1 | 45 | 0 | 0 |
| **infra** | 0 | 37 | 5 | 0 |
