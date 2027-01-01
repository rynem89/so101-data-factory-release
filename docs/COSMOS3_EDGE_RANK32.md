# Cosmos3-Edge R32 LoRA — Training & Architecture Guide

> [← Back to README](../README.md) · [Dedicated Cosmos3-Edge Recipe Card](recipes/cosmos3_edge.md) · [Quickstart](QUICKSTART.md) · [Training Recipes](TRAINING_RECIPES.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md)

**Cosmos3-Edge** (`lerobot/Cosmos3-Edge`, 4.6B World-Action Model) is our most **sample-efficient** policy on the flagship `handover` benchmark (`Clean100`, `locked40`, simulation only): **`29/40` `RW1650+retreat` (`28/40` `Strict1050`) on only `~256K` training draws (`3.37` passes)** — roughly **`7×` fewer draws** than Diffusion (`1.792M`) and ACT (`1.792M`).

- **Private Hugging Face adapter:** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (adapter weights only; download the base model directly from Hugging Face below)
- **Training dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)

## 1. Upstream Base Model & Setup

Requires the separate **LeRobot v0.7.1** training environment (`.venv-train`) — see [Quickstart](QUICKSTART.md#install-note-lerobot-v071--hugging-face-auth) for install steps.

- **Base model:** [`lerobot/Cosmos3-Edge`](https://huggingface.co/lerobot/Cosmos3-Edge/tree/35d07f7f5ebedc020125dd06e87eee47109276ed) (`rev 35d07f7f5ebedc020125dd06e87eee47109276ed`)
- **Tokenizer files:** [`nvidia/Cosmos3-Edge`](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81) (`rev 09e9b1216e26fbd0e7e3e8472b0b5e5953335c81`, small tokenizer/processor files only)
- **Terms:** [OpenMDW 1.1](https://openmdw.ai/license/1-1/) · [NVIDIA Cosmos 3 docs](https://docs.nvidia.com/cosmos/latest/cosmos3/model_reference.html) · [LeRobot Cosmos3 docs](https://huggingface.co/docs/lerobot/en/cosmos3)

```bash
hf auth login
hf download lerobot/Cosmos3-Edge --revision 35d07f7f5ebedc020125dd06e87eee47109276ed
```

## 2. Why This Recipe Reached `29/40` on `~256K` Draws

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
| Exposure | `32,000` applied updates (`64,000` microsteps, `B4 × accum 2`), **`255,997` actual draws (`3.37` passes)** |
| **Benchmark (`locked40`, SIM)** | **`29/40` `RW1650+retreat`** (`17/20` nom, `12/20` rand) · **`28/40` `Strict1050`** · `27/40` `Strict900` |
| **Policy-Only Latency (RTX 5090)** | **`648.97 ms` mean / `618.13 ms` p50 / `776.32 ms` p95** (`1.62×` / `1.55×` / `1.94×` of `400 ms` budget; prior 40-seed batch run `~6 s`) |

### Latency Trade-Off & What Breaks If Changed

- **Real-time trade-off:** Cosmos3-Edge is the **highest-accuracy / most sample-efficient** model (`29/40` on `~256K` draws), whereas **Diffusion (`56.51 ms` mean)** and **ACT (`21.50 ms` mean)** comfortably beat the `400 ms` `H=8` real-time budget. For live 20 Hz control with Cosmos, use chunk buffering or fewer UniPC denoising steps.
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
| **RTX 5090** | 32 GB | **`4 × 2`** | **`8`** | **`BF16` + grad ckpt** | **Reference qualified** (`32K` applied in `~6 h 53 m`) |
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

## 5. Evaluation & Exact Reference Pins

```bash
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
