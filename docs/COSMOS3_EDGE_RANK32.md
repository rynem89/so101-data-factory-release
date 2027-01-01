# Cosmos3-Edge R32 LoRA — Training & Architecture Guide

> [← Back to README](../README.md) · [Dedicated Cosmos3-Edge Recipe Card](recipes/cosmos3_edge.md) · [Quickstart](QUICKSTART.md) · [Training Recipes](TRAINING_RECIPES.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md)

**Cosmos3-Edge** (`lerobot/Cosmos3-Edge`, 4.6B World-Action Model) is our most **sample-efficient** policy on the flagship `handover` benchmark (`Clean100`, `locked40`, simulation only): **`36/40` (90.0%) `RW1650` Basket Task Completion** (`34/40` `RW1650+retreat` (Retreat-Inclusive), `32/40` `Strict1050`, `29/40` `Strict900`) on **`~288K` cumulative training draws (`3.79` passes)** — `32K` base (`29/40` basket / `+retreat`) + `4K` low-LR cosine tail (`5e-5 → 2.5e-6`).

- **Public Hugging Face adapter (`36K` EMA, `1740283f4fbf`):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (adapter weights only; download the base model directly from Hugging Face below)
- **Training dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)

## 1. Upstream Base Model & Setup

Requires the separate **LeRobot v0.7.1** training environment (`.venv-train`) — see [Quickstart](QUICKSTART.md#install-note-lerobot-v071--hugging-face-auth) for install steps.

- **Base model:** [`lerobot/Cosmos3-Edge`](https://huggingface.co/lerobot/Cosmos3-Edge/tree/35d07f7f5ebedc020125dd06e87eee47109276ed) (`rev 35d07f7f5ebedc020125dd06e87eee47109276ed`)
- **Tokenizer files:** [`nvidia/Cosmos3-Edge`](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81) (`rev 09e9b1216e26fbd0e7e3e8472b0b5e5953335c81`, small tokenizer/processor files only)
- **Terms:** [OpenMDW 1.1](https://openmdw.ai/license/1-1/) · [NVIDIA Cosmos 3 docs](https://docs.nvidia.com/cosmos/latest/cosmos3/model_reference.html) · [LeRobot Cosmos3 docs](https://huggingface.co/docs/lerobot/en/cosmos3)

```bash
# Our adapter repo is public & ungated (no login needed).
# Authenticate with .venv-train/bin/hf auth login ONLY if upstream OpenMDW models require acceptance/login.
.venv-train/bin/hf download lerobot/Cosmos3-Edge --revision 35d07f7f5ebedc020125dd06e87eee47109276ed
.venv-train/bin/hf download rynem8/so101-newton-cosmos3-edge-clean100-r32-ema --revision 1740283f4fbf3265c88364e99b94faa6b378cabc --local-dir checkpoints/cosmos_r32_ema
```

## 2. Why This Recipe Reached `34/40` (`36/40` Basket) on `~288K` Draws

Four design choices drove the result:

1. **Fresh action interface (`load_action_modules=false`):** initializes and fully trains the 5 action projection tensors (`action2llm`, `llm2action`, `action_modality_embed` — **`8,458,240` params**) instead of reusing mismatched embodiment weights.
2. **LoRA `r=32, α=64, dropout=0` on the generation stream:** adapts all 112 `q/k/v/o` generation attention projections (`224` low-rank tensors — **`12,845,056` params**). Combined trainable scope: **`21,303,296` params (`229` tensors)** while keeping the 4.6B backbone & vision encoder frozen.
3. **Idle-frame cutoff (`drop_n_last_frames=65`):** the native sampler drops the final 65 frames per episode (not just 16) and masks fixed-zero idle streaks (`min_streak=18`), leaving `76,027` active anchors so the world-action model stops wasting capacity predicting parked home frames.
4. **Power-EMA + exact prompt:** updates Power-EMA (`sigma_rel=0.1`) once per applied optimizer step (`lr_lora=5e-4`, `lr_action=2.5e-4`, `wd=0`, 500 warmup → linear decay to 0 over 32K applied steps, `B4 × accum 2 = eff B8`), conditioned on the exact full handover prompt (UTF-8 SHA `5ee9de4a…`).

| Setting | Verified Value |
|---|---|
| Inputs | `3 × 480×480` RGB (`overview`, `left_wrist`, `right_wrist` → `256×256` composite canvas) + `12D` measured state (`n_obs=1`) + task text |
| Actions | `chunk_size=16` absolute joint targets (radians), executes `H=8` (`400 ms` chunk budget), UniPC `30` steps |
| Precision / Memory | `float32` model + `BF16` accelerator, gradient checkpointing, SDPA, frozen vision encoder |
| Exposure | `36,000` applied updates (`32K` base + `4K` low-LR cosine tail `5e-5→2.5e-6`), **`287,997` cumulative draws (`3.79` passes)** |
| **Benchmark (`locked40`, SIM)** | **`36/40` (90.0%) `RW1650` Basket** (`16/20` nom, `20/20` rand) · **`34/40` (85.0%) `RW1650+retreat` (Retreat-Inclusive)** (`16/20` nom, `18/20` rand) · **`32/40` `Strict1050`** (`16/16`) · `29/40` `Strict900` |
| **Policy-Only Latency (RTX 5090, `4-seed preview`)** | **`615.94 ms` mean / `608.91 ms` p50 / `648.50 ms` p95** (`1.54×` mean / `1.62×` p95 **`above 400 ms chunk budget`**) |

### Latency Trade-Off & What Breaks If Changed

- **Latency trade-off:** Cosmos3-Edge `36K` EMA achieves **`36/40` RW basket / `34/40` +retreat on `~288K` draws**, whereas **Diffusion (`56.51 ms` `4-seed` mean)**, **X-VLA (`57.78 ms` `locked40` mean; `62.68 ms` `4-seed` mean)**, **SmolVLA (`89.89 ms` `locked40` mean; `94.28 ms` `4-seed` mean)**, and **ACT (`21.50 ms` `4-seed` mean)** all keep **policy latency within `400 ms` chunk budget**. For live 20 Hz control with Cosmos, use chunk buffering or fewer UniPC denoising steps.
- **What breaks if changed:**
  - Changing LoRA rank breaks adapter checkpoint resume.
  - Dropping the saved native processor / quantile normalization stats or altering the exact task prompt breaks inference.
  - Re-enabling `drop_n_last_frames=16` re-introduces idle end-of-episode frames that dilute action learning.
  - Feeding the legacy auxiliary `36D` column or `action.delta_norm_12` breaks causality — always use `12D` measured state only.

## 3. GPU Hardware Table (`--data-profile fresh` / `causal12`)

| GPU Class | VRAM | Physical × Accum | Effective Batch | Precision | Notes |
|---|---:|---|---:|---|---|
| **RTX 3090** | 24 GB | `2 × 4` | `8` | `BF16` + grad ckpt | Candidate (verify peak VRAM) |
| **RTX 4090** | 24 GB | `2 × 4` or `4 × 2` | `8` | `BF16` + grad ckpt | Candidate (verify peak VRAM) |
| **RTX 5090** | 32 GB | **`4 × 2`** | **`8`** | **`BF16` + grad ckpt** | **Reference qualified** (`24,808 s` / `6h 53m 28s` `0→32K` base + `3,040 s` / `50m 40s` `32K→36K` tail = **`27,848 s` / `7h 44m 08s` cumulative**; `40K` end: `31,015 s`) |
| **A100 40–80 GB** | 40–80 GB | `4 × 2` or `8 × 1` | `8` | `BF16` + grad ckpt | Candidate (more headroom for larger microbatch) |

## 4. Copy-Paste Training Commands

### A. Fresh Custom Factory Dataset (`handover`, `stack`, `sorting`, `box`)

```bash
python scripts/factory.py train --task sorting --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache "$HUB" --updates 1000 --save-every-applied 500 \
  --cpu-receipt outputs/cosmos_cpu.json --out outputs/cosmos_sort --check
```

Replace `--check` with `--execute --explicit-go` after reviewing the CPU preflight receipt.

### B. Clean100 `causal12` Reproduction (`train_cosmos.py`)

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src"
python scripts/export_cosmos_training_contract.py --dataset "$DATA" --out "$WAM"
python scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" --out "$OUT" --mode plan
python scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" --out "$OUT" --mode cpu-preflight --cpu-receipt "$CPU_RECEIPT"
```

After reviewing the CPU receipt, launch live with `CUDA_VISIBLE_DEVICES=0`, `--mode execute --cpu-receipt "$CPU_RECEIPT" --cpu-receipt-sha "$CPU_SHA" --wall-s 28800 --explicit-go`.

For the **`32K → 36K` low-LR cosine tail**, pass `--warm-start-ema <base_out>/lerobot_run/checkpoints/064000/pretrained_model_ema --tail-updates 4000 --mode plan` to `scripts/train_cosmos.py` to generate the exact `lerobot-train` `native_argv` (`peak_lr=5e-5 → 2.5e-6`, `warmup=200`, `decay=8000`, `wd=0.0`, `PowerEMA 0.1`). Both dataset (`meta/tasks.parquet`) and runtime prompt override (`SHA 5ee9de4a...`) explicitly request returning arms home — see [docs/recipes/cosmos3_edge.md](recipes/cosmos3_edge.md#prompt--data-contract-exact-two-prompt-architecture).

## 5. Evaluation & Exact Reference Pins

```bash
# CPU preflight check (live --execute --explicit-go additionally requires
# --qualification, --qualification-sha, --approval, and --approval-sha)
python scripts/factory.py evaluate --task handover --model cosmos --split locked40 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" \
  --checkpoint /path/to/ema_bundle --dataset /path/to/clean100 \
  --hub-cache "$HUB" --out outputs/eval_cosmos_locked40 --check
```

- **Exact config manifest:** [`configs/cosmos_rank32_clean100.json`](../configs/cosmos_rank32_clean100.json)
- **EMA adapter SHA-256:** `a1cdc515065745eee259d083af9bf548cd826540538be3e71821f222265c7641`
- **`locked40` eval receipt SHA-256:** `ab71a61e75752afe3b4cf49f3bd11edda219e2f610371e0a5bc2757198d8e3ca`
- **Portable evaluation guide:** [COSMOS3_PORTABLE_EVALUATION.md](COSMOS3_PORTABLE_EVALUATION.md)

[← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Training Recipes](TRAINING_RECIPES.md)
