# X-VLA v5 12K PowerEMA Recipe (`880M` Soft-Prompted VLA)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![X-VLA Architecture](../../assets/media/arch/xvla_architecture.svg)

**X-VLA v5 12K PowerEMA** (`lerobot/xvla-base`, 880M soft-prompted Vision-Language-Action Transformer, `action_mode="auto"`, `12 → 20 → 12`) is the verified X-VLA champion on `handover` (`Clean100`, `locked40`, simulation only): **`24/40` (60.0%) `RW1650` Basket-Placement Success (Primary)** / **`24/40` (60.0%) `RW1650+retreat` (Retreat-Inclusive)** (`11/20` nom, `13/20` rand) and **`24/40` (60.0%) `Strict1050`** (`11/20` nom, `13/20` rand) at **`57.78 ms` mean / `57.74 ms` p50** (`0.14×` of `400 ms` `H=8` budget) on **`192K` draws (`2.33×` passes)**.

- **Base model:** [`lerobot/xvla-base`](https://huggingface.co/lerobot/xvla-base) + pinned BART tokenizer
- **Hosted on Hugging Face (public & ungated):** [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) (`0dee555a42b4fc1a7f7507294572e6ea82b221de`)
- **Dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Verified result JSON:** [`results/xvla_clean100_verified.json`](../../results/xvla_clean100_verified.json)
- **Previews:** 2 verified passing closed-loop clips (`5002` nom, `5105` rand) attached below and on HF (`5001` & `5101` timed out during single-seed `N=1` recording and are withheld).

## Verified Passing Eval Previews (`Strict1050` + `RW1650+retreat`)

| Nominal Seed `5002` (`787` frames, PASS) | Randomized Seed `5105` (`772` frames, PASS) |
|---|---|
| ![X-VLA v5 12K seed 5002 pass](../../assets/media/eval/xvla_seed5002_nom.gif) | ![X-VLA v5 12K seed 5105 pass](../../assets/media/eval/xvla_seed5105_rand.gif) |

*Policy-only latency: **`57.78 ms`** `locked40` mean; 4-seed preview (`5001, 5002, 5101, 5105`; `n=610` calls): **`62.68 / 61.48 / 65.07 ms`** (`mean/p50/p95`, `0.16×/0.15×/0.16×` — **policy latency within `400 ms` chunk budget**), acc L2 `5.2882 / 12.5701 rad/s²`, jerk L2 `185.6803 / 432.9505 rad/s³`, boundary/within `0.035 / 0.0204 rad` (`1.716×`).*

## Download & Inspect Checkpoint (Hosted on Hugging Face)

```bash
# Public ungated repo (no hf auth login required)
.venv-train/bin/hf download rynem8/so101-newton-xvla-clean100-ema --revision 0dee555a42b4fc1a7f7507294572e6ea82b221de --local-dir checkpoints/xvla_v5_12k_ema
# Note: X-VLA closed-loop evaluation is a standalone LeRobot policy-server recipe
# (not wired into built-in scripts/factory.py evaluate / scripts/eval_closed_loop.py,
# which currently ship built-in evaluators for act, diffusion, and cosmos).
# Browse all 40 verified per-seed outcomes right now in Eval Studio:
python scripts/factory.py studio --host 127.0.0.1 --port 8420
```

## Winning `v5 12K PowerEMA` Settings & Copy-Paste Command (`lerobot-train`)

| Parameter | Value | Why It Matters |
|---|---|---|
| `action_mode` | `"auto"` | Bridges `12D` SO-101 joints through native `20D` latent (`12→20→12`) |
| `chunk_size` / `n_action_steps` | `30` / `8` | Matches `400 ms` chunk budget at `20 Hz` |
| Effective batch | `16` (`B4 × accum 4`) | Stable FP32 master + BF16 autocast optimization |
| EMA | **GPU FP32 `PowerEMA` (`sigma_rel=0.1`)** | Lifted `v4 8K` (`21/40` RW, `19/40` Strict) → **`v5 12K EMA` (`24/40` RW & Strict)** |
| Schedule / Weight decay | **`12K` cosine decay, `WD=0.0`** | Preserves pretrained VLA projection stability (`192K` draws / `2.33×` passes) |
| Tokenizer | Local pinned BART tokenizer | Deterministic offline prompt encoding |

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
  --ema.type=power \
  --ema.sigma_rel=0.1 \
  --steps=12000 \
  --save_freq=4000 \
  --save_checkpoint=true \
  --trackio.enable=false \
  --output_dir=outputs/xvla_v5_12k_ema
```

## Prompt & Data Contract

| Field | Used by X-VLA? | Notes |
|---|---|---|
| **3 MP4 streams (`480×480 @ 20 Hz`)** | **Yes** | Exact order: `overview`, `left_wrist`, `right_wrist` |
| **`observation.state` (`12D` rad)** | **Yes** | Measured joint angles (left 6, right 6), mapped into `20D` latent |
| **`action` (`12D` rad)** | **Yes** | Absolute joint targets, decoded `20D → 12D`, executes `H=8` |
| **`meta/tasks.parquet` prompt** | **Required** | `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."` |

## GPU Hardware Scaling Table

Full cross-platform & RAM audit: [Hardware Compatibility Matrix](../HARDWARE_AND_PERFORMANCE.md). RTX 50-series GPUs are not required beyond VRAM/CUDA compatibility.

| GPU Class | VRAM | Physical × Accum | Effective Batch | Precision | Tier / Notes |
|---|---:|---|---:|---|---|
| **RTX 3090 / 4090** | 24 GB | `2 × 8` | `16` | FP32 master + `BF16` autocast | **Untested candidate** (tight; `v5 12K` peaked at `24.53 GiB` res. @ `B4×4` on 5090) |
| **RTX 5090** | 32 GiB | **`4 × 4`** | **`16`** | **FP32 master + `BF16` autocast + PowerEMA** | **Minimum tested / Recommended (verified reference)** (`24,719 MiB` / `24.14 GiB` alloc, `25,120 MiB` / `24.53 GiB` res.; driver total `Not recorded`; `~97.8 min`; `17,247 MiB` eval w/ sim; `3,378 MiB` server *(inference-only)*) |
| **A100 40–80 GB** | 40–80 GB | `8 × 2` or `16 × 1` | `16` | FP32 master + `BF16` autocast + PowerEMA | **Untested candidate** |

> **What Breaks If Changed:** Non-`auto` action modes misalign the `12D` bimanual joints. Missing/unpinned BART tokenizer breaks offline startup. Training to `16K` slightly overfits (`24/40 → 21/40` RW).

## Evaluation Progression (`handover`, `Clean100`, Simulation Only)

**Metric Definitions (SIM Only):** **`RW1650` Basket-Placement Success (Primary)** = full pickup, handover, and settled cube in basket within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`RW1650+retreat` (Retreat-Inclusive)** = same basket completion **plus** 3 s resting home dwell. **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`.

| Checkpoint (`locked40`) | Exposure | **`RW1650` Basket (Primary)** | `RW1650+retreat` (Nom / Rnd) | `Strict1050` (Nom / Rnd) | `Strict900` | Policy Latency (`mean / p50`, vs `400 ms`) | Eval Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v5 12K PowerEMA` (Champion)** | **`192K` (`2.33×`)** | **`24/40` (60.0%)** | `24/40` (`11/20 · 13/20`) | **`24/40` (`11/20 · 13/20`)** | **`23/40`** | **`57.78 / 57.74 ms`** (**`0.14×` RT**) | `17,247 MiB` |
| `v5 16K PowerEMA` | `256K` (`3.10×`) | `21/40` (52.5%) | `21/40` (`11/20 · 10/20`) | `20/40` (`10/20 · 10/20`) | `20/40` | `61.70 / 61.22 ms` (`0.15×` RT) | `18,466 MiB` |
| `v4 8K` (no EMA) | `128K` (`1.55×`) | `21/40` (52.5%) | `21/40` (`10/20 · 11/20`) | `19/40` (`9/20 · 10/20`) | `19/40` | `67.11 / 67.14 ms` (`0.17×` RT) | `17,698 MiB` |
| `v4 3K` (no EMA) | `48K` (`0.58×`) | `16/40` (40.0%) | `16/40` (`10/20 · 6/20`) | `13/40` (`8/20 · 5/20`) | `11/40` | `57.64 / 57.66 ms` (`0.14×` RT) | `17,347 MiB` |

*`v5 12K PowerEMA` notes: `5` torque guards, `11` timeouts, `0` distractor contacts, `36` OOB scalars (`4` exec `H=8`, `32` tail-only, seeds `[5016, 5102]`, `left_joint_3`, max excess `0.011942 rad`). Top 4 passing seeds: `5001, 5002` (nom) + `5101, 5105` (rand).*

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
