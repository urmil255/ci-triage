# CI triage eval

- **classifier:** qwen3.5:4b @ http://localhost:11434/v1
- **dataset:** data/dataset.jsonl
- **split:** eval
- **3-class labels from:** human

| Metric | Value |
|---|---|
| Jobs evaluated | 121 |
| Valid JSON verdicts | 100.0% |
| 3-class accuracy (119 labeled) | 84.9% |
| 3-class macro-F1 | 83.2% |
| Retry decision accuracy (55 reruns) | 74.5% |
| Retry precision (auto-reruns that would pass) | 86.0% |
| Retry recall (passing reruns caught) | 82.2% |
| Latency p50 / p95 | 10,258 ms / 16,596 ms |
| Avg tokens in / out | 3,033 / 130 |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| flaky | 80.0% | 64.5% | 71.4% | 31 |
| real | 80.4% | 97.8% | 88.2% | 46 |
| infra | 94.7% | 85.7% | 90.0% | 42 |

## Confusion matrix (rows = truth)

| | flaky | real | infra | invalid |
|---|---|---|---|---|
| **flaky** | 20 | 9 | 2 | 0 |
| **real** | 1 | 45 | 0 | 0 |
| **infra** | 4 | 2 | 36 | 0 |
