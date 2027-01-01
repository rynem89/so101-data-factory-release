# X-VLA (`auto` 12→20→12) Recipe (`880M` Soft-Prompted VLA)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![X-VLA Architecture](../../assets/media/arch/xvla_architecture.svg)

**X-VLA** (`lerobot/xvla-base`, 880M soft-prompted Vision-Language-Action Transformer) adapts to bimanual SO-101 `12D` control via **`action_mode="auto"`**, projecting our `12D` absolute joint state/actions through its native `20D` latent action space (`12 → 20 → 12`).

- **Base model:** [`lerobot/xvla-base`](https://huggingface.co/lerobot/xvla-base) + pinned BART tokenizer
- **Dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Training environment:** [LeRobot v0.7.1 setup](../TRAINING_RECIPES.md#lerobot-v071-training-environment-setup) (`lerobot==0.7.1`, separate `.venv-train`)
- **Current status:** **`v5 12K PowerEMA` `locked40` complete: `24/40` (60.0%) RW1650+retreat (`11/20` nom, `13/20` rand) / `24/40` Strict1050 (`57.78 ms` mean, `0.14×` of `400 ms` `H=8` budget)** · HF destination: [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) *(weights staged separately by owner)*

## Key Recipe Settings

| Parameter | Value | Why It Matters |
|---|---|---|
| `action_mode` | `"auto"` | Bridges `12D` SO-101 joints to native `20D` action space (`12→20→12`) |
| `chunk_size` / `n_action_steps` | `30` / `8` | Matches `400 ms` chunk execution budget at `20 Hz` |
| Effective batch | `16` (`B4 × accum 4` or `B8 × 2`) | Stable optimization with FP32 master weights |
| Precision | **FP32 master + BF16 autocast** | Prevents silent drift in soft-prompt/projection layers |
| Weight decay | **`0.0`** | Preserves pretrained VLA projection stability |
| Tokenizer | Local pinned BART tokenizer | Required for offline training & deterministic prompt encoding |

## Copy-Paste Training Command

```bash
lerobot-train \
  --policy.path=/path/to/xvla_base_snapshot \
  --policy.action_mode=auto \
  --policy.chunk_size=30 \
  --policy.n_action_steps=8 \
  --policy.optimizer_weight_decay=0.0 \
  --policy.tokenizer_name=/path/to/bart_tokenizer_pinned \
  --policy.push_to_hub=false \
  --dataset.repo_id="rynem8/so101-newton-clean100-causal12" \
  --dataset.root=/path/to/clean100-causal12 \
  --batch_size=4 \
  --accelerator.gradient_accumulation.steps=4 \
  --accelerator.mixed_precision=bf16 \
  --steps=8000 \
  --output_dir=outputs/xvla_auto_clean100_8k
```

## Prompt & Data Contract

| Field | Used by X-VLA? | Notes |
|---|---|---|
| **3 MP4 streams (`480×480 @ 20 Hz`)** | **Yes** | Exact order: `overview`, `left_wrist`, `right_wrist` |
| **`observation.state` (`12D` rad)** | **Yes** | Measured joint angles (left 6, right 6), mapped into `20D` latent |
| **`action` (`12D` rad)** | **Yes** | Absolute joint targets, decoded `20D → 12D`, executes `H=8` |
| **`meta/tasks.parquet` prompt** | **Required** | BART-tokenized exact handover prompt: `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."` |

## GPU Hardware Scaling Table

| GPU Class | VRAM | Physical × Accum | Effective Batch | Precision | Notes |
|---|---:|---|---:|---|---|
| **RTX 3090** | 24 GB | `2 × 8` | `16` | FP32 master + `BF16` autocast | Candidate (check VRAM) |
| **RTX 4090** | 24 GB | `4 × 4` | `16` | FP32 master + `BF16` autocast | Candidate (check VRAM) |
| **RTX 5090** | 32 GB | **`4 × 4`** | **`16`** | **FP32 master + `BF16` autocast** | **Reference qualified** (`21,360 MiB` alloc / `22,152 MiB` res.; `24,574–25,943 MiB` total train; `17,347 MiB` eval; `3,378 MiB` server) |
| **A100 40–80 GB** | 40–80 GB | `8 × 2` or `16 × 1` | `16` | FP32 master + `BF16` autocast | Candidate |

> **What Breaks If Changed:** Using non-`auto` action modes drops or misaligns the `12D` bimanual joints. Passing an unpinned or missing BART tokenizer fails offline startup or changes prompt embeddings. Reordering cameras breaks view grounding.

## Evaluation Status (`handover`, `Clean100`, SIM Only)

| Stage | Exposure | `RW1650+retreat` | `Strict1050` | Notes |
|---|---:|---:|---:|---|
| `dev4` (`stage3k`) | `48K` draws | `1/4` | `1/4` | Verified development gate |
| **`dev4` (`stage8k`)** | **`128K` draws** | **`3/4`** | **`3/4`** | **Best verified `dev4` checkpoint** |
| `dev4` (`stage16k`) | `256K` draws | `1/4` | `1/4` | Verified development gate |
| **`locked40` (`v4 stage3k`)** | **`48K` draws** | **`16/40` (`10/20 · 6/20`)** | **`13/40`** | Verified baseline (`57.64 ms` mean, `17,347 MiB` eval VRAM) |
| **`locked40` (`v4 stage8k`)** | **`128K` draws** | **`21/40` (`10/20 · 11/20`)** | **`19/40` (`9/20 · 10/20`)** | **`v4` baseline (`0` guards, `67.11 ms` mean, `17,698 MiB` eval VRAM; `17` OOB scalars: `4` in `H=8`, `13` tail on `left_joint_3`)** |
| **`locked40` (`v5 16K PowerEMA`)** | **`256K` draws (`3.10×`)** | **`21/40` (`11/20 · 10/20`)** | **`20/40` (`10/20 · 10/20`)** | `3` guards, `61.70 ms` mean, `18,466 MiB` eval VRAM (`9` OOB scalars, `0` in `H=8`) |
| **`locked40` (`v5 12K PowerEMA`, Champion)** | **`192K` draws (`2.33×`)** | **`24/40` (`11/20 · 13/20`)** | **`24/40` (`11/20 · 13/20`)** | **`23/40` Strict900, `57.78 ms` mean (`0.14×` RT), `17,247 MiB` eval VRAM, `5` guards, `11` timeouts (`36` OOB scalars: `4` in `H=8`, `32` tail on `left_joint_3`); top passing seeds `5001, 5002` (nom) + `5101, 5105` (rand)** |

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
