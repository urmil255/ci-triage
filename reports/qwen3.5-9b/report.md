# CI triage eval

- **classifier:** qwen3.5:9b @ http://localhost:11434/v1
- **dataset:** data/dataset.jsonl
- **split:** eval
- **3-class labels from:** human

| Metric | Value |
|---|---|
| Jobs evaluated | 121 |
| Valid JSON verdicts | 100.0% |
| 3-class accuracy (119 labeled) | 82.4% |
| 3-class macro-F1 | 80.3% |
| Retry decision accuracy (55 reruns) | 72.7% |
| Retry precision (auto-reruns that would pass) | 84.1% |
| Retry recall (passing reruns caught) | 82.2% |
| Latency p50 / p95 | 19,868 ms / 34,848 ms |
| Avg tokens in / out | 3,111 / 158 |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| flaky | 78.3% | 58.1% | 66.7% | 31 |
| real | 79.6% | 93.5% | 86.0% | 46 |
| infra | 88.1% | 88.1% | 88.1% | 42 |

## Confusion matrix (rows = truth)

| | flaky | real | infra | invalid |
|---|---|---|---|---|
| **flaky** | 18 | 9 | 4 | 0 |
| **real** | 2 | 43 | 1 | 0 |
| **infra** | 3 | 2 | 37 | 0 |
