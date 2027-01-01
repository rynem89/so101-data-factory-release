# Cosmos3-Edge R32 LoRA Recipe (`21.3M` Trainable on 4.6B WAM)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![Cosmos3-Edge R32 Architecture](../../assets/media/arch/cosmos3_edge_architecture.svg)

**Cosmos3-Edge R32 `36K` EMA** (`lerobot/Cosmos3-Edge`, 4.6B World-Action Model) is our **accuracy & sample-efficiency leader** on `handover` (`Clean100`, `locked40`, simulation only): **`34/40` (85.0%) `RW1650+retreat`** (`16/20` nom, `18/20` rand), **`36/40` (90.0%) `RW1650` basket** (`16/20` nom, **`20/20` rand**), **`32/40` (80.0%) `Strict1050`** (`16/20` nom, `16/20` rand), and **`29/40` (72.5%) `Strict900`** on only **`~288K` cumulative draws (`3.79×` passes)** — roughly **`6.2×` fewer draws** than ACT and Diffusion.

- **Hosted on Hugging Face (not tracked in Git; private during review):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (`3d09891cda89028db59206db12b3e972f8cf97a7` — replaced superseded `32K` weights in-place; LoRA adapter only; upstream base [`lerobot/Cosmos3-Edge`](https://huggingface.co/lerobot/Cosmos3-Edge/tree/35d07f7f5ebedc020125dd06e87eee47109276ed) downloaded separately)
- **Download base + adapter & evaluate:**
  ```bash
  hf download lerobot/Cosmos3-Edge --revision 35d07f7f5ebedc020125dd06e87eee47109276ed
  hf download rynem8/so101-newton-cosmos3-edge-clean100-r32-ema --local-dir checkpoints/cosmos_r32_ema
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

*3rd passing clip (`cosmos36k_seed5003.mp4`, nominal, `772` frames) is hosted on the [private HF model card](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema). Failed clip `cosmos36k_seed5101.mp4` (`guard_violation`) is withheld.*

## Copy-Paste Training & `32K → 36K` Tail Commands

```bash
python scripts/factory.py train --task sorting --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache /path/to/hf/hub --updates 1000 --save-every-applied 500 \
  --cpu-receipt outputs/cosmos_cpu.json --out outputs/cosmos_sort --check
```

Replace `--check` with `--execute --explicit-go` after reviewing the CPU receipt. Reference config: [`configs/cosmos_rank32_clean100.json`](../../configs/cosmos_rank32_clean100.json).

**`32K → 36K` Low-LR Cosine Tail Continuation (used to produce the `34/40` champion):**
```bash
# Resume from 32K applied EMA checkpoint (microstep 64000) for 4K applied (8K microsteps)
# AdamW (lr=5e-5, wd=0.0, betas=[0.9, 0.99], grad_clip=1.0), cosine_decay_with_warmup
# (num_warmup_steps=200, num_decay_steps=8000, peak_lr=5e-5, decay_lr=2.5e-6), B4x2=8, PowerEMA sigma_rel=0.1
python scripts/factory.py train --task handover --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache /path/to/hf/hub --updates 4000 --save-every-applied 4000 \
  --cpu-receipt outputs/cosmos_tail_cpu.json --out outputs/cosmos_r32_tail_32k_to_36k --check
```

## Prompt & Data Contract

| Field | Used by Cosmos3-Edge? | Notes |
|---|---|---|
| **3 MP4 streams (`480×480 @ 20 Hz`)** | **Yes** | Composite `256×256` canvas (`overview`, `left_wrist`, `right_wrist`, `n_obs=1`) |
| **`observation.state` (`12D` rad)** | **Yes** | Measured joint angles only (never legacy `36D` or `action.delta_norm_12`) |
| **`action` (`12D` rad)** | **Yes** | Predicts `chunk_size=16`, executes `H=8` (`400 ms`), UniPC `30` steps |
| **`meta/tasks.parquet` prompt** | **Required** | Exact handover prompt: `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."` |

## GPU Hardware Scaling Table

| GPU Class | VRAM | Physical × Accum | Effective Batch | Precision | Notes |
|---|---:|---|---:|---|---|
| **RTX 3090** | 24 GB | `2 × 4` *(direct `lerobot-train`)* | `8` | `BF16` + grad ckpt | Candidate (`scripts/train_cosmos*.py` pins `B4×2=8`) |
| **RTX 4090** | 24 GB | `2 × 4` or `4 × 2` | `8` | `BF16` + grad ckpt | Candidate (verify peak VRAM) |
| **RTX 5090** | 32 GiB | **`4 × 2`** | **`8`** | **`BF16` + grad ckpt** | **Reference qualified** (`19.57 GiB` tail / `19.72 GiB` base PyTorch `mem_gb`; `24,275 MiB` eval w/ sim; `12,721 MiB` server) |
| **A100 40–80 GB** | 40–80 GB | `4 × 2` or `8 × 1` | `8` | `BF16` + grad ckpt | Candidate (extra microbatch headroom) |

> **What Breaks If Changed:** Changing LoRA rank breaks checkpoint resume. Dropping the saved native processor or altering the exact task prompt breaks inference. Reverting `drop_n_last_frames=65` to `16` floods updates with parked home frames. Latency trade-off: **`615.94 ms` mean / `608.91 ms` p50 / `648.50 ms` p95** (`1.54×–1.62×` of `400 ms` budget — **not real-time capable** at `H=8`; highest accuracy model).

## Verified `locked40` Progression (SIM Only)

**Metric Definitions (SIM Only):** **`RW1650+retreat`** = full task + 3 s home dwell within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`RW1650` Basket** = same relaxed placement without mandatory retreat. **`Strict1050`** / **`Strict900`** = full task + 3 s home dwell within **`52.5 s`** / **`45.0 s`**, failing on in-jaw slip `>5 mm` or `>10°`.

| Checkpoint | `RW1650+retreat` (Nom / Rnd) | `RW1650` Basket (Nom / Rnd) | `Strict1050` (Nom / Rnd) | `Strict900` | Exposure | Policy Latency (`mean / p95`, vs `400 ms`) |
|---|---:|---:|---:|---:|---:|---:|
| `32K` applied (base) | `29/40` (`17/12`) | `29/40` (`17/12`) | `28/40` (`17/11`) | `27/40` | `~256K` (`3.37×`) | `648.97 / 776.32 ms` (`1.62×`) |
| **`36K` applied (Champion)** | **`34/40` (85.0%)** (`16/18`) | **`36/40` (90.0%)** (`16/20`) | **`32/40` (80.0%)** (`16/16`) | **`29/40` (72.5%)** | **`~288K` (`3.79×`)** | `615.94 / 648.50 ms` (`1.54×` / `1.62×` — > budget) |
| `40K` applied (tail end) | `27/40` (`13/14`) | `29/40` (`14/15`) | `24/40` (`11/13`) | `22/40` | `~320K` (`4.21×`) | — |

*4-seed smoothness telemetry (`36K` EMA, `5001,5003,5100,5101`): acc L2 `8.2214 / 12.8734 rad/s²`, jerk L2 `295.7175 / 457.365 rad/s³`, boundary/within `0.0339 / 0.0325 rad` (`1.043×`). Eval summary SHA-256: `d8dbc0f2222b618581139698d3b3abe95c036ef40f8e29cf0f25643e64e69342`.*

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
