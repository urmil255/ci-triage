# ci-triage

**Is this CI failure a flaky test, a broken CI environment, or a real bug?**
ci-triage reads the failed job's log and answers in a few seconds, using a small
open-weight model that runs on your own hardware. Logs and code never leave.

```
$ ci-triage triage examples/go_test_race.log
Verdict:    flaky  (confidence 0.86)
Key error:  WARNING: DATA RACE in (*Pool).markDone
Test:       TestWorkerPool_DrainsQueue
Summary:    A data race between markDone and Pending makes the drain count off by one.
Next step:  Rerun to unblock, then guard Pool.done with a mutex or atomic.
```
<sub>Illustrative output. Run it yourself and paste your real one here.</sub>

## The problem

Every engineering team reruns red builds by hand. Flaky tests get rerun until they
pass, real failures get rerun and waste another 20 minutes, and runner or registry
outages get blamed on whoever opened the PR. The real question for each failure is
simple: **retry automatically, or send it to the author?**

## Why an open-weight model

- **Privacy.** CI logs hold source code, internal hostnames and sometimes secrets.
  Many companies can't send them to a hosted API.
- **Cost at CI volume.** A busy monorepo fails thousands of jobs a week. A local
  model costs nothing per call.
- **The task is narrow.** Classifying a log excerpt doesn't need a frontier model.
  A fine-tuned 4B model can be enough, and the eval below shows how close it gets.

## How it works

```mermaid
flowchart LR
  A[Failed CI job] --> B[GitHub API<br/>job log]
  B --> C[Excerpt builder<br/>error windows + tail,<br/>secrets masked]
  C --> D[Open-weight model<br/>Ollama · MLX · vLLM<br/>JSON-schema output]
  D --> E{Verdict}
  E -->|flaky / infra| F[Rerun]
  E -->|real| G[PR comment<br/>for the author]
```

- **Excerpt builder** (`logs.py`): strips timestamps and ANSI codes, keeps about
  12 lines around each error line plus the tail, and fits everything into a
  12,000-character budget so an 8B-class model can read it.
- **Classifier** (`llm.py`): one code path for any OpenAI-compatible server, using
  JSON-schema constrained output with automatic fallback, one repair retry, and
  token and latency accounting. Schema fields are ordered so the model writes the
  evidence before it commits to a category.
- **Baseline** (`rules.py`): a regex classifier that every model has to beat.

## Quickstart (Mac, 16 GB)

```bash
# 0. What am I running on?
sysctl -n machdep.cpu.brand_string; sysctl -n hw.memsize | awk '{print $1/1073741824 " GB"}'; df -h / | tail -1

# 1. Tools
brew install python@3.12 ollama
brew services start ollama
ollama pull qwen3.5:9b        # ~7 GB; qwen3.5:4b is the faster option

# 2. Install
cd ~/code/ci-triage
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q

# 3. Try it
ci-triage triage examples/pytest_assertion.log --backend rules   # no model needed
ci-triage triage examples/npm_registry_reset.log                 # uses Ollama
ci-triage triage examples/go_test_race.log --model qwen3.5:4b --show-excerpt
```

Any OpenAI-compatible server works: `--base-url` and `--model`, or the
`CI_TRIAGE_BASE_URL`, `CI_TRIAGE_MODEL` and `CI_TRIAGE_API_KEY` variables.

## Build a real dataset

Public repos give you real failures for free. When someone reruns a failed job on
the same commit, the result is a label:

| Failed, then on rerun… | Means | Silver label |
|---|---|---|
| passed | nondeterministic | `flaky`, or `infra` if an infra pattern matches |
| failed again | deterministic | `real` |

```bash
export GITHUB_TOKEN=$(gh auth token)       # any token works for public repos
ci-triage collect apache/airflow --max-runs 150
ci-triage collect home-assistant/core --max-runs 150 --unlabeled 50
ci-triage label data/dataset.jsonl         # hand-label the eval split (aim for 150+)
```

Records are split 80/20 into train and eval **by workflow run**, so attempts of one
run never land in both. Logs expire after 90 days, so collect from active repos.
Choose repos that use the stack you want to show (Python, Node, Go, Java).

## Evaluate

```bash
ci-triage eval data/dataset.jsonl --backend rules          --out reports/rules
ci-triage eval data/dataset.jsonl --model qwen3.5:4b       --out reports/qwen3.5-4b
ci-triage eval data/dataset.jsonl --model qwen3.5:9b       --out reports/qwen3.5-9b
# optional hosted baseline (public OSS logs only); any OpenAI-compatible API
CI_TRIAGE_API_KEY=... ci-triage eval data/dataset.jsonl --base-url <url> --model <name> \
  --concurrency 4 --price-in <usd-per-1M> --price-out <usd-per-1M> --out reports/hosted
```

Each run writes `predictions.jsonl`, `metrics.json` and `report.md`. Two kinds of scores:

- **Retry decision** on every rerun job: did "flaky or infra → rerun" match what
  the rerun actually did? No hand labels needed, and it's the number a team cares
  about. Precision is the share of auto-reruns that pass. Recall is the share of
  passing reruns that get caught.
- **3-class accuracy and macro-F1** on human labels only. Silver infra labels come
  from the same regexes as the baseline, so scoring against them would favor it.

### Results

| Setup | Retry acc. | Retry precision | 3-class acc. | Valid JSON | p50 / p95 | $ / 1k jobs |
|---|---|---|---|---|---|---|
| regex baseline | | | | 100% | <1 ms | 0 |
| qwen3.5:4b · Ollama · MacBook Air | | | | | | 0 |
| qwen3.5:9b · Ollama · MacBook Air | | | | | | 0 |
| qwen3.5-4B + LoRA · MLX | | | | | | 0 |
| hosted model (optional) | | | | | | |

<sub>Fill this in from your `report.md` files. Report the dataset size and date next to it.</sub>

## Fine-tune a small model

See [finetune/README.md](finetune/README.md). In short: run the 9B model on the train
split as a teacher, keep only the examples where it agrees with the label, and train
a LoRA on a 4-bit 4B model with MLX on the Mac. Then evaluate it with the same
command as above.

## GitHub Action

`.github/workflows/triage.yml` runs after the `CI` workflow fails and comments the
verdict on the PR, editing its earlier comment rather than adding a new one. By
default it runs `qwen3.5:4b` on the runner's CPU through an Ollama service container,
which is free but slow. Set the repo variables `CI_TRIAGE_BASE_URL` and `CI_TRIAGE_MODEL`
to use your own server instead. Test it locally with:

```bash
ci-triage gh-comment --repo owner/name --run-id <id> --dry-run
```

## Security notes

- The workflow uses `workflow_run`, so it never checks out or runs PR code.
- Log text is untrusted: a PR can print anything. The prompt says so, and the
  comment renderer escapes model output (no links, no @-mentions, no HTML).
- `redact()` masks common token formats before a log reaches the model. It's a
  safety net, not a guarantee. GitHub already masks registered secrets as `***`.
- Verdicts are suggestions. Wire auto-retry only on high-confidence `flaky` or `infra`
  verdicts, and cap it at one retry.

## Limits and roadmap

A single log can't always separate flaky from real. Next steps, roughly in order:

- [ ] Test history as a feature: has this test failed on `main` in the last N days?
- [ ] Group failures by error signature across PRs to find the top flaky tests.
- [ ] Auto-retry policy (one retry, confidence threshold) behind a flag.
- [ ] vLLM serving benchmark on a rented GPU: throughput and $ per 1k jobs.
- [ ] GitLab CI and Jenkins log adapters.

## License

MIT
