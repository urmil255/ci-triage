# CI triage eval

- **classifier:** qwen3.5:4b @ http://localhost:11434/v1
- **dataset:** data/dataset.jsonl
- **split:** eval
- **3-class labels from:** human

| Metric | Value |
|---|---|
| Jobs evaluated | 121 |
| Valid JSON verdicts | 100.0% |
| 3-class accuracy (119 labeled) | 84.0% |
| 3-class macro-F1 | 82.6% |
| Retry decision accuracy (55 reruns) | 72.7% |
| Retry precision (auto-reruns that would pass) | 87.5% |
| Retry recall (passing reruns caught) | 77.8% |
| Latency p50 / p95 | 10,840 ms / 17,093 ms |
| Avg tokens in / out | 3,111 / 132 |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| flaky | 86.4% | 61.3% | 71.7% | 31 |
| real | 75.0% | 97.8% | 84.9% | 46 |
| infra | 97.3% | 85.7% | 91.1% | 42 |

## Confusion matrix (rows = truth)

| | flaky | real | infra | invalid |
|---|---|---|---|---|
| **flaky** | 19 | 11 | 1 | 0 |
| **real** | 1 | 45 | 0 | 0 |
| **infra** | 2 | 4 | 36 | 0 |
