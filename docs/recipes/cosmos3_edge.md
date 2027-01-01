# Cosmos3-Edge R32 LoRA Recipe (`21.3M` Trainable on 4.6B WAM)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![Cosmos3-Edge R32 Architecture](../../assets/media/arch/cosmos3_edge_architecture.svg)

**Cosmos3-Edge R32 `36K` EMA** (`lerobot/Cosmos3-Edge`, 4.6B World-Action Model) is our **accuracy & sample-efficiency leader** on `handover` (`Clean100`, `locked40`, simulation only): **`36/40` (90.0%) `RW1650` Basket Task Completion** (`16/20` nom, **`20/20` rand**), **`34/40` (85.0%) `RW1650+retreat` (Retreat-Inclusive)** (`16/20` nom, `18/20` rand), **`32/40` (80.0%) `Strict1050`** (`16/20` nom, `16/20` rand), and **`29/40` (72.5%) `Strict900`** on only **`~288K` cumulative draws (`3.79×` passes)** — roughly **`6.2×` fewer draws** than ACT and Diffusion.

- **Hosted on Hugging Face (public & ungated):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (`1740283f4fbf3265c88364e99b94faa6b378cabc` — replaced superseded `32K` weights in-place; LoRA adapter only; upstream base [`lerobot/Cosmos3-Edge`](https://huggingface.co/lerobot/Cosmos3-Edge/tree/35d07f7f5ebedc020125dd06e87eee47109276ed) downloaded separately)
- **Download base + adapter & evaluate:**
  ```bash
  # Our adapter is public & ungated; use .venv-train/bin/hf auth login only if upstream OpenMDW models require it.
  .venv-train/bin/hf download lerobot/Cosmos3-Edge --revision 35d07f7f5ebedc020125dd06e87eee47109276ed
  .venv-train/bin/hf download rynem8/so101-newton-cosmos3-edge-clean100-r32-ema --revision 1740283f4fbf3265c88364e99b94faa6b378cabc --local-dir checkpoints/cosmos_r32_ema
  python scripts/factory.py evaluate --task handover --model cosmos --split locked40 \
    --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --asset-root "$SO101_ASSET_ROOT" \
    --checkpoint checkpoints/cosmos_r32_ema --dataset "$DATA" --hub-cache "$HF_HUB_CACHE" \
    --record-videos failed --out outputs/eval_cosmos_40 --check
  ```
- **Dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Training environment:** [LeRobot v0.7.1 setup](../TRAINING_RECIPES.md#lerobot-v071-training-environment-setup) (`lerobot==0.7.1`, `peft>=0.14.0`, separate `.venv-train`)
- **Extended engineering notes:** [COSMOS3_EDGE_RANK32.md](../COSMOS3_EDGE_RANK32.md) · [COSMOS3_PORTABLE_EVALUATION.md](../COSMOS3_PORTABLE_EVALUATION.md)

## Why This Recipe Reached `34/40` (`36/40` Basket) on `~288K` Draws

1. **Fresh action interface (`load_action_modules=false`):** fully trains 5 action tensors (`action2llm`, `llm2action`, `action_modality_embed` = `8.46M` params).
2. **LoRA `r=32, α=64, dropout=0`:** adapts 112 generation attention projections (`12.85M` params) for **`21.30M` total trainable params**.
3. **Idle-frame cutoff (`drop_n_last_frames=65`):** drops parked end-of-episode frames + masks zero-motion streaks (`min_streak=18`), leaving `76,027` active anchors.
4. **Power-EMA (`sigma_rel=0.1`) + 4K Low-LR Cosine Tail (`32K → 36K`):** base leg `B4 × accum 2 = eff B8` (`lr_lora=5e-4`, `lr_action=2.5e-4`, `wd=0`) over `32K` applied updates, followed by a `4K` applied (`8K` micro-step) low-LR cosine tail (`peak_lr=5e-5 → decay_lr=2.5e-6`, `num_warmup_steps=200`, `num_decay_steps=8000`). That tail lifted `RW1650+retreat` `29→34/40`, `RW1650` basket `29→36/40`, and `Strict1050` `28→32/40` (continuing to `40K` regressed to `27/40` RW+retreat / `24/40` Strict1050).

## Verified Passing Eval Previews (`36K` EMA, `Strict1050` + `RW1650+retreat`)

| Nominal Seed `5001` (`794` frames) | Randomized Seed `5100` (`995` frames) |
|---|---|
| ![Cosmos 36K seed 5001 pass](../../assets/media/eval/cosmos36k_seed5001_nom.gif) | ![Cosmos 36K seed 5100 pass](../../assets/media/eval/cosmos36k_seed5100_rand.gif) |

*3rd passing clip (`cosmos36k_seed5003.mp4`, nominal, `772` frames) is hosted on the [public HF model card](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema). Failed clip `cosmos36k_seed5101.mp4` (`guard_violation`) is withheld.*

## Copy-Paste Training & `32K → 36K` Tail Commands

### A. Fresh Training (`32K` base on `Clean100 causal12` or custom `fresh` datasets)

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src"
# Plan & generate mandatory CPU preflight receipt (record its SHA-256!)
python scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" \
  --out outputs/cosmos_base_32k --mode plan
python scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" \
  --out outputs/cosmos_base_32k --mode cpu-preflight --cpu-receipt outputs/cosmos_cpu.json
export CPU_SHA=$(sha256sum outputs/cosmos_cpu.json | cut -d' ' -f1)

# Live GPU execute (requires explicit CPU receipt SHA + --explicit-go)
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/train_cosmos.py \
  --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" \
  --out outputs/cosmos_base_32k --mode execute \
  --cpu-receipt outputs/cosmos_cpu.json --cpu-receipt-sha "$CPU_SHA" --wall-s 28800 --explicit-go
```

For custom factory datasets (`stack`, `sorting`, `box`, or custom `handover`), use `scripts/factory.py train --task <task> --model cosmos --data-profile fresh ... --cpu-receipt outputs/cosmos_cpu.json --check`. Reference config: [`configs/cosmos_rank32_clean100.json`](../../configs/cosmos_rank32_clean100.json).

### B. `32K → 36K` Low-LR Cosine Tail Continuation (produced the `36/40` Basket / `34/40` +Retreat champion)

`scripts/train_cosmos.py --warm-start-ema <base_out>/lerobot_run/checkpoints/064000/pretrained_model_ema --tail-updates 4000` loads the trained PEFT adapter + action heads via `--policy.path=<warm_start_ema>` (verified against LeRobot v0.7.1 `TrainPipelineConfig.validate()`) and runs through the **exact same patched `worker()`** so all three patches remain active (`drop_n_last_frames=65`, `Cosmos3IdleFrameProcessorStep.min_streak=18`, and runtime prompt override `SHA 5ee9de4a...`):

```bash
# 1. Inspect the warm-start tail plan JSON (CPU-only)
python scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" \
  --warm-start-ema outputs/cosmos_base_32k/lerobot_run/checkpoints/064000/pretrained_model_ema \
  --tail-updates 4000 --out outputs/cosmos_r32_tail_32k_to_36k --mode plan

# 2. Run CPU preflight and capture its SHA-256 receipt
python scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" \
  --warm-start-ema outputs/cosmos_base_32k/lerobot_run/checkpoints/064000/pretrained_model_ema \
  --tail-updates 4000 --out outputs/cosmos_r32_tail_32k_to_36k \
  --mode cpu-preflight --cpu-receipt outputs/cosmos_tail_cpu.json
export TAIL_CPU_SHA=$(sha256sum outputs/cosmos_tail_cpu.json | cut -d' ' -f1)

# 3. Execute live tail continuation (peak_lr=5e-5 -> decay_lr=2.5e-6, warmup=200,
#    decay=8000, B4x2=8, wd=0.0, PowerEMA 0.1) via patched worker()
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/train_cosmos.py \
  --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" \
  --warm-start-ema outputs/cosmos_base_32k/lerobot_run/checkpoints/064000/pretrained_model_ema \
  --tail-updates 4000 --out outputs/cosmos_r32_tail_32k_to_36k --mode execute \
  --cpu-receipt outputs/cosmos_tail_cpu.json --cpu-receipt-sha "$TAIL_CPU_SHA" --wall-s 14400 --explicit-go
```

> **Live Cosmos Evaluation Gate (`--execute`):** `--check` validates CPU preflight only. Live closed-loop evaluation (`--execute --explicit-go`) via `scripts/eval_cosmos_portable.py` requires **all four receipt flags** (`--qualification`, `--qualification-sha`, `--approval`, `--approval-sha` matching the dataset manifest, adapter SHA-256, and owner lock) alongside `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## Prompt & Data Contract (Exact Two-Prompt Architecture)

| Field | Used by Cosmos3-Edge? | Notes |
|---|---|---|
| **3 MP4 streams (`480×480 @ 20 Hz`)** | **Yes** | Composite `256×256` canvas (`overview`, `left_wrist`, `right_wrist`, `n_obs=1`) |
| **`observation.state` (`12D` rad)** | **Yes** | Measured joint angles only (never legacy `36D` or `action.delta_norm_12`) |
| **`action` (`12D` rad)** | **Yes** | Predicts `chunk_size=16`, executes `H=8` (`400 ms`), UniPC `30` steps |
| **On-disk `meta/tasks.parquet` prompt** | Stored in dataset | `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."` (consumed directly by SmolVLA and custom datasets) |
| **Runtime model-input prompt override** | **Injected to Cosmos3-Edge & X-VLA** | `"Pick up the red cube with the left arm and hand it over in mid-air to the right arm. Return the left arm to its home pose while the right arm moves the red cube above the basket. Place the red cube in the basket by releasing it, then return the right arm to its home pose. Leave all other objects undisturbed."` (UTF-8 SHA-256 `5ee9de4aefe50a3f608e40c91f0d24c0f903e49821121114b6aba035435c451f`). Replaces the shorter `tasks.parquet` string at the model/server input only; both explicitly specify returning arms home. |

## GPU Hardware Scaling Table

Full cross-platform & RAM audit: [Hardware Compatibility Matrix](../HARDWARE_AND_PERFORMANCE.md). RTX 50-series GPUs are not required beyond VRAM/CUDA compatibility.

| GPU Class | VRAM | Physical × Accum | Effective Batch | Precision | Tier / Notes |
|---|---:|---|---:|---|---|
| **RTX 3090 / 4090** | 24 GB | `2 × 4` *(direct `lerobot-train`)* | `8` | `BF16` + grad ckpt | **Untested candidate** (`scripts/train_cosmos*.py` pins `B4×2=8`) |
| **RTX 5090** | 32 GiB | **`4 × 2`** | **`8`** | **`BF16` + grad ckpt** | **Minimum tested / Recommended (verified reference)** (`24,808 s` base + `3,040 s` tail = **`27,848 s` / `7h 44m 08s` cumulative**; `19.57 GiB` tail / `19.72 GiB` base PyTorch `mem_gb`; `24,275 MiB` eval w/ sim; `12,721 MiB` server *(inference-only)*) |
| **A100 40–80 GB** | 40–80 GB | `4 × 2` or `8 × 1` | `8` | `BF16` + grad ckpt | **Untested candidate** (extra microbatch headroom) |

> **What Breaks If Changed:** Changing LoRA rank breaks checkpoint resume. Dropping the saved native processor or altering the exact runtime prompt (`SHA 5ee9de4a...`) breaks inference. Reverting `drop_n_last_frames=65` to `16` floods updates with parked home frames. Latency trade-off (`4-seed preview`): **`615.94 ms` mean / `608.91 ms` p50 / `648.50 ms` p95** (`1.54×` mean / `1.62×` p95 **`above 400 ms chunk budget`** at `H=8`).

## Verified `locked40` Progression (SIM Only)

**Metric Definitions (SIM Only):** **`RW1650` Basket Completion (Primary)** = full pickup, mid-air handover, and settled cube inside the basket within **`82.5 s`** (`1,650` ticks), all hard safety guards active. **`RW1650+retreat` (Retreat-Inclusive)** = same basket completion **plus** 3 s home dwell. **`Strict1050`** / **`Strict900`** = full task + 3 s home dwell within **`52.5 s`** / **`45.0 s`**, failing on in-jaw slip `>5 mm` or `>10°`.

| Checkpoint | Task Completion: `RW1650` Basket (Nom / Rnd) | `RW1650+retreat` (Retreat-Inclusive) (Nom / Rnd) | `Strict1050` (Nom / Rnd) | `Strict900` | Exposure | Policy Latency (`4-seed preview` `mean / p95`, vs `400 ms`) |
|---|---:|---:|---:|---:|---:|---:|
| `32K` applied (base) | `29/40` (`17/12`) | `29/40` (`17/12`) | `28/40` (`17/11`) | `27/40` | `~256K` (`3.37×`) | `648.97 / 776.32 ms` (`1.62× / 1.94×` > `400 ms`) |
| **`36K` applied (Champion)** | **`36/40` (90.0%)** (`16/20`) | **`34/40` (85.0%)** (`16/18`) | **`32/40` (80.0%)** (`16/16`) | **`29/40` (72.5%)** | **`~288K` (`3.79×`)** | `615.94 / 648.50 ms` (`1.54× / 1.62×` > `400 ms`) |
| `40K` applied (tail end) | `29/40` (`14/15`) | `27/40` (`13/14`) | `24/40` (`11/13`) | `22/40` | `~320K` (`4.21×`) | — |

*4-seed smoothness telemetry (`36K` EMA, `5001,5003,5100,5101`): acc L2 `8.2214 / 12.8734 rad/s²`, jerk L2 `295.7175 / 457.365 rad/s³`, boundary/within `0.0339 / 0.0325 rad` (`1.043×`). Eval summary SHA-256: `d8dbc0f2222b618581139698d3b3abe95c036ef40f8e29cf0f25643e64e69342`.*

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
