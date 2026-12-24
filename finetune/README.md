# Fine-tune a 4B model on your Mac with MLX

Goal: get a small model (fast, cheap, fits anywhere) close to the 9B model on this
one task, and prove it with the same eval.

Works on Apple Silicon with 16 GB. On a MacBook Air, expect training to slow down
as the chip heats up. Close other heavy apps first.

## 1. Teacher predictions on the train split

The 9B model writes the explanations, and your labels decide the category.

```bash
ci-triage eval data/dataset.jsonl --split train --label-sources human,rerun \
  --model qwen3.5:9b --out reports/teacher-9b
```

If you use a hosted model as the teacher instead, check that provider's terms on
using outputs to train other models first.

## 2. Export chat-format training data

```bash
ci-triage export-sft data/dataset.jsonl --teacher reports/teacher-9b/predictions.jsonl \
  --out finetune/data
```

This keeps only examples where the teacher's category matches the label, so the
explanation never argues for the wrong answer. It writes `train.jsonl` and
`valid.jsonl` with `{"messages": [...]}` rows. The prompt is built by the same
`build_messages()` used at inference. **If you change `prompts.py`, re-export and
retrain.**

## 3. Train a LoRA adapter

```bash
pip install -e '.[finetune]'

# Pick a 4-bit MLX conversion of a ~4B instruct model, e.g. search
# https://huggingface.co/mlx-community for "Qwen3.5-4B" and copy the repo id.
BASE=mlx-community/<Qwen3.5-4B 4-bit repo id>

mlx_lm.lora --model "$BASE" --train --data finetune/data \
  --batch-size 1 --num-layers 8 --iters 600 --max-seq-length 4096 \
  --mask-prompt --grad-checkpoint --adapter-path finetune/adapters
```

Memory levers if you run out on 16 GB: lower `--max-seq-length` (and export with a
smaller excerpt), lower `--num-layers`, keep `--batch-size 1`. Watch validation
loss. If it rises while training loss falls, stop earlier (fewer `--iters`).

Flags change between mlx-lm releases. If one is rejected, check `mlx_lm.lora --help`.

## 4. Serve and evaluate

```bash
mlx_lm.fuse --model "$BASE" --adapter-path finetune/adapters --save-path finetune/fused
mlx_lm.server --model finetune/fused --port 8080

# in another terminal
ci-triage eval data/dataset.jsonl --base-url http://localhost:8080/v1 \
  --model finetune/fused --out reports/qwen3.5-4b-lora
```

Also evaluate the untuned base (`--model "$BASE"` on the same server) so the
results table shows what the fine-tune bought you: base 4B → tuned 4B → 9B.

## What to report

- Examples used (train / valid), dropped disagreements, iterations, training time.
- Retry precision and 3-class accuracy before and after, with p50 / p95 latency.
- One failure the tuned model still gets wrong, and why.
