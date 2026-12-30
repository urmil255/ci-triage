# CI triage eval

- **classifier:** qwen3.5:9b @ http://localhost:11434/v1
- **dataset:** data/dataset.jsonl
- **split:** eval
- **3-class labels from:** human

| Metric | Value |
|---|---|
| Jobs evaluated | 121 |
| Valid JSON verdicts | 100.0% |
| 3-class accuracy (119 labeled) | 72.3% |
| 3-class macro-F1 | 66.3% |
| Retry decision accuracy (55 reruns) | 65.5% |
| Retry precision (auto-reruns that would pass) | 90.6% |
| Retry recall (passing reruns caught) | 64.4% |
| Latency p50 / p95 | 20,277 ms / 36,652 ms |
| Avg tokens in / out | 2,655 / 150 |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| flaky | 72.7% | 25.8% | 38.1% | 31 |
| real | 63.1% | 89.1% | 73.9% | 46 |
| infra | 86.0% | 88.1% | 87.1% | 42 |

## Confusion matrix (rows = truth)

| | flaky | real | infra | invalid |
|---|---|---|---|---|
| **flaky** | 8 | 20 | 3 | 0 |
| **real** | 2 | 41 | 3 | 0 |
| **infra** | 1 | 4 | 37 | 0 |
