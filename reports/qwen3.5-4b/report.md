# CI triage eval

- **classifier:** qwen3.5:4b @ http://localhost:11434/v1
- **dataset:** data/dataset.jsonl
- **split:** eval
- **3-class labels from:** human

| Metric | Value |
|---|---|
| Jobs evaluated | 121 |
| Valid JSON verdicts | 100.0% |
| 3-class accuracy (119 labeled) | 67.2% |
| 3-class macro-F1 | 65.2% |
| Retry decision accuracy (55 reruns) | 67.3% |
| Retry precision (auto-reruns that would pass) | 93.5% |
| Retry recall (passing reruns caught) | 64.4% |
| Latency p50 / p95 | 11,750 ms / 17,388 ms |
| Avg tokens in / out | 2,655 / 125 |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| flaky | 58.3% | 45.2% | 50.9% | 31 |
| real | 59.4% | 89.1% | 71.3% | 46 |
| infra | 96.2% | 59.5% | 73.5% | 42 |

## Confusion matrix (rows = truth)

| | flaky | real | infra | invalid |
|---|---|---|---|---|
| **flaky** | 14 | 16 | 1 | 0 |
| **real** | 5 | 41 | 0 | 0 |
| **infra** | 5 | 12 | 25 | 0 |
