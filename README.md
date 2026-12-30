# ci-triage

**Is this CI failure a flaky test, a broken CI environment, or a real bug?**
ci-triage reads the failed job's log and answers in seconds (typically 11 s with the 4B model on
a MacBook Air), using a small open-weight model that runs on your own hardware. Logs and code never leave.

```
$ ci-triage triage examples/pytest_assertion.log
Verdict:    real  (confidence 0.95)
Key error:  assert 25.0 == 22.5
Test:       test_cart_total_with_coupon
Summary:    The test failed because the calculated cart total (25.0) does not match the expected value (22.5), indicating a logic error in the coupon application or total calculation.
Next step:  Review the implementation of the `apply_coupon` method and `total` calculation to ensure the discount is applied correctly.
```
<sub>Real output from `qwen3.5:9b` on a synthetic example log.</sub>

**Result so far:** on 119 labeled failures from five public repos, a local 4B model picks the
right cause 84% of the time, up from 67% in the first version and against 52% for a regex baseline.
[Full results and limits](#results).

## See it on a pull request

[![CI triage comment on a pull request: verdict "Real failure", the key error, and a next step that names src/ci_triage/metrics.py](docs/demo-comment.png)](https://github.com/urmil255/ci-triage/pull/1)

<sub>A real comment from `qwen3.5:4b` on GitHub's free runner. The [demo pull request](https://github.com/urmil255/ci-triage/pull/1)
has a bug on purpose; the bot names the file with the bug, not just the test that caught it.</sub>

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
  The eval below shows how far 4B and 9B models get without any fine-tuning.

## How it works

```mermaid
flowchart LR
  A[Failed CI job] --> B[GitHub API<br/>job log]
  A --> H[GitHub API<br/>changed files,<br/>test history]
  H --> D
  B --> C[Excerpt builder<br/>error windows + tail,<br/>secrets masked]
  C --> D[Open-weight model<br/>Ollama · MLX · vLLM<br/>JSON-schema output]
  D --> E{Verdict}
  E -->|flaky / infra| F[Rerun]
  E -->|real| G[PR comment<br/>for the author]
```

- **Excerpt builder** (`logs.py`): strips timestamps and ANSI codes, keeps about
  12 lines around each error line plus the tail, and fits everything into a
  12,000-character budget so an 8B-class model can read it. When a log has too many errors,
  failures reported by the build or test tool win over errors that running apps log.
- **GitHub facts** (`context.py`): the files the PR changed, and whether the same test or error
  failed on other branches before this run.
- **Advice check** (`advice.py`): plain code that replaces advice naming a file found in neither
  the log nor the change, or blaming only a test file the PR didn't touch.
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
ci-triage collect rust-lang/cargo --max-runs 150 --max-pages 100 --unlabeled 50 --eval-pct 50
ci-triage label data/dataset.jsonl         # hand-label the eval split (aim for 150+)
```

Records are split into train and eval **by workflow run**, so attempts of one run never
land in both. The default is 80/20; the results below used `--eval-pct 50`. Logs expire after 90 days, so collect from active repos.
Choose repos that use the stack you want to show (Python, Node, Go, Java).

## Evaluate

```bash
ci-triage eval data/dataset.jsonl --backend rules          --out reports/rules
# data/context.jsonl is included; for your own data: ci-triage context data/dataset.jsonl --out data/context.jsonl
ci-triage eval data/dataset.jsonl --context data/context.jsonl --model qwen3.5:4b --out reports/qwen3.5-4b
ci-triage eval data/dataset.jsonl --context data/context.jsonl --model qwen3.5:9b --out reports/qwen3.5-9b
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

Measured in December 2026 on a MacBook Air (M5, 16 GB) with Ollama 0.40.25, no fine-tuning.

| Setup | 3-class acc. | Macro-F1 | Retry acc. | Retry precision | Retry recall | Valid JSON | p50 / p95 |
|---|---|---|---|---|---|---|---|
| always "rerun" | – | – | **81.8%** | 81.8% | 100% | – | – |
| regex baseline | 52.1% | 45.7% | 43.6% | **88.9%** | 35.6% | 100% | 1 / 2 ms |
| qwen3.5:4b | **84.0%** | **82.6%** | 72.7% | 87.5% | 77.8% | 100% | 10.8 / 17.1 s |
| qwen3.5:9b | 82.4% | 80.3% | 72.7% | 84.1% | 82.2% | 100% | 19.9 / 34.8 s |

<sub>3-class scores: 119 labeled failures. Retry scores: 55 failures that were rerun on the same commit.
Measured on battery power.</sub>

How many of each class were found (recall):

| Class | Logs | Regex | 4B | 9B |
|---|---|---|---|---|
| real | 46 | 97.8% | 97.8% | 93.5% |
| infra | 42 | 11.9% | 85.7% | 88.1% |
| flaky | 31 | 38.7% | 61.3% | 58.1% |

What changed since the first version, on the same 119 logs:

| | v0.1 | v0.2 | Fixed / broken | Sign test |
|---|---|---|---|---|
| qwen3.5:4b | 67.2% | **84.0%** | 23 / 3 | p < 0.001 |
| qwen3.5:9b | 72.3% | **82.4%** | 17 / 5 | p = 0.017 |

What this shows:

- **Better input beat a bigger model.** The gain came from the excerpt builder and clearer
  instructions, tuned together, so their separate shares aren't known.
- **4B is enough here.** It matches 9B (3 vs 5 logs, p = 0.73) in about half the time.
- **Test history and changed files did not raise accuracy.** 4B scored 84.9% without them and 84.0% with
  them, a difference of one log. Only 9 of the 139 eval logs had a failure seen on two or more other
  branches, and for 48 no older log was available. They stay because changed files let the
  advice name the right source file.
- **Flaky is still the weak spot.** 4B called 11 of 31 flaky failures "real".
- **Neither model beats always rerunning on retry accuracy.** People mostly rerun jobs they
  expect to pass, and 45 of the 55 did. 4B's retry precision also fell from 93.5% to 87.5%
  as it caught more of the reruns that pass (64.4% to 77.8%).
- **The confidence value is not useful yet.** Most wrong answers came with 0.95.

**Read the v0.2 scores with care.** v0.1's mistakes on this eval set had been seen before v0.2 was designed,
so these scores may be a little optimistic. v0.2 was tuned on a separate practice set
(`data/dev.jsonl`, 71 logs labeled by an AI assistant and not reviewed by a person), then
run once on the eval set. A fresh set of logs would be stronger evidence.
Reports for both versions are in [reports/](reports/).

How the eval set was made:

- Failures from quarkus (40), cargo (40), uv (21), airflow (9) and keycloak (9).
- Labels were suggested by an AI assistant and approved by me for 105 of the 119 logs.
  I labeled the other 14 myself. Rerun results were used as evidence where they existed.
- 20 of the 159 logs reviewed were too unclear to label and are left out of the 3-class scores,
  so real-world accuracy may be lower.
- One cause repeated many times is capped at 3 logs, which set aside another 20.
- For v0.1, the excerpt builder was improved after reading some of these logs, but before any
  model was scored on them.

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
  comment renderer escapes model output (no links, no @-mentions, no HTML). File and
  branch names from PRs are treated the same way.
- `redact()` masks common token formats before a log reaches the model. It's a
  safety net, not a guarantee. GitHub already masks registered secrets as `***`.
- Verdicts are suggestions. If you wire up auto-retry, cap it at one retry, and don't gate it
  on the confidence value, which didn't separate right from wrong answers in the eval.

## Limits and roadmap

A single log can't always separate flaky from real. Next steps, roughly in order:

- [x] Test history and changed files. No accuracy gain so far; a longer history may help.
- [ ] A fresh eval set that nobody has looked at.
- [ ] Group failures by error signature across PRs to find the top flaky tests.
- [ ] Auto-retry policy (one retry) behind a flag, once confidence is calibrated.
- [ ] vLLM serving benchmark on a rented GPU: throughput and $ per 1k jobs.
- [ ] GitLab CI and Jenkins log adapters.

## License

MIT
