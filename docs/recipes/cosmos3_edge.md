# Cosmos3-Edge R32 LoRA Recipe (`21.3M` Trainable on 4.6B WAM)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![Cosmos3-Edge R32 Architecture](../../assets/media/arch/cosmos3_edge_architecture.svg)

**Cosmos3-Edge R32** (`lerobot/Cosmos3-Edge`, 4.6B World-Action Model) is our **accuracy & sample-efficiency leader** on `handover` (`Clean100`, `locked40`, simulation only): **`29/40` `RW1650+retreat` (`28/40` `Strict1050`) on only `~256K` draws (`3.37` passes)** — roughly **`7×` fewer draws** than ACT and Diffusion.

- **Hosted on Hugging Face (not tracked in Git; private during review):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (LoRA adapter only; upstream base [`lerobot/Cosmos3-Edge`](https://huggingface.co/lerobot/Cosmos3-Edge/tree/35d07f7f5ebedc020125dd06e87eee47109276ed) downloaded separately)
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

## Why This Recipe Reached `29/40` on `~256K` Draws

1. **Fresh action interface (`load_action_modules=false`):** fully trains 5 action tensors (`action2llm`, `llm2action`, `action_modality_embed` = `8.46M` params).
2. **LoRA `r=32, α=64, dropout=0`:** adapts 112 generation attention projections (`12.85M` params) for **`21.30M` total trainable params**.
3. **Idle-frame cutoff (`drop_n_last_frames=65`):** drops parked end-of-episode frames + masks zero-motion streaks (`min_streak=18`), leaving `76,027` active anchors.
4. **Power-EMA (`sigma_rel=0.1`):** `B4 × accum 2 = eff B8`, `lr_lora=5e-4`, `lr_action=2.5e-4`, `wd=0`, 500 warmup → linear decay over `32K` applied updates.

## Copy-Paste Training Command

```bash
python scripts/factory.py train --task sorting --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache /path/to/hf/hub --updates 1000 --save-every-applied 500 \
  --cpu-receipt outputs/cosmos_cpu.json --out outputs/cosmos_sort --check
```

Replace `--check` with `--execute --explicit-go` after reviewing the CPU receipt. Reference config: [`configs/cosmos_rank32_clean100.json`](../../configs/cosmos_rank32_clean100.json).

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
| **RTX 5090** | 32 GiB | **`4 × 2`** | **`8`** | **`BF16` + grad ckpt** | **Reference qualified** (`19.72 GiB` PyTorch `mem_gb`; total train GPU `Not recorded`; `24,561 MiB` eval w/ sim; `13,123 MiB` server) |
| **A100 40–80 GB** | 40–80 GB | `4 × 2` or `8 × 1` | `8` | `BF16` + grad ckpt | Candidate (extra microbatch headroom) |

> **What Breaks If Changed:** Changing LoRA rank breaks checkpoint resume. Dropping the saved native processor or altering the exact task prompt breaks inference. Reverting `drop_n_last_frames=65` to `16` floods updates with parked home frames. Latency trade-off: **`648.97 ms` mean / `776.32 ms` p95** (`1.62×` of `400 ms` budget) — buffer chunks or lower UniPC steps for real-time 20 Hz control.

## Verified `locked40` Summary (SIM Only)

**Metric Definitions (SIM Only):** **`RW1650+retreat`** = full task + 3 s home dwell within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`.

| Checkpoint | `RW1650+retreat` (Nom / Rnd) | `Strict1050` (Nom / Rnd) | Exposure | Policy Latency (`mean / p95`, vs `400 ms`) |
|---|---:|---:|---:|---:|
| **Cosmos3-Edge R32 `32K` EMA** | **29/40 (72.5%)** (`17/20 · 12/20`) | **28/40 (70.0%)** (`17/20 · 11/20`) | `~256K` (`3.37×`) | `648.97 / 776.32 ms` (`1.62×` — > `400 ms` budget) |

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
