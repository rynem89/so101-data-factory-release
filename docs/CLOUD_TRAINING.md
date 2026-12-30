# Cloud & Rental GPU Training Guide (Training-Only Scope)

> **TRAINING-ONLY UNLESS SEPARATELY GPU-QUALIFIED**
> Cloud and rental GPUs (GCP, AWS, Vast/RunPod/Lambda, Colab) are candidate hosts for **policy training (`ACT Adaptive v2` & `Diffusion`)** using pinned `lerobot==0.7.1` / `torch==2.15.0`. Exact cloud ACT/Diffusion end-to-end runs have not been demonstrated; see the [owner-run Colab walkthrough](CLOUD_TRAINING_WALKTHROUGH.md). They are **NOT** qualified for the native **Isaac Lab 3.1 + `ovphysx` + `ovrtx`** data factory unless separately verified on Linux x86_64 with compatible drivers and licensed local SO-101 dual USD assets. Public Colab L4 (observed driver `580.82.07`, Python `3.13.18`, missing native Isaac Lab 3.1 + proprietary NVIDIA `ovphysx`/`ovrtx` wheels) remains **factory-runtime `HOLD`**.
> For Cosmos3-Edge, use the separate [native rank32 recipe](COSMOS3_EDGE_RANK32.md), with its exact installed source/base-model/data and external evaluator requirements. The ACT/Diffusion commands below do not qualify Cosmos on fresh cloud hardware.

---

## 1. Environment Setup (Pinned `lerobot==0.7.1`, Offline Safe)

Use a fresh Python 3.12 virtual environment isolated from any Isaac Lab simulator environment:

```bash
# 1. Unpack clean immutable snapshot (never mount a mutable dev tree)
mkdir -p "$HOME/work/so101" && cd "$HOME/work/so101"
git clone --depth 1 <YOUR_REPO_URL> factory && cd factory
# Or: tar -xzf so101_factory_rc.tar.gz -C "$HOME/work/so101/factory"

# 2. Install pinned LeRobot training stack
python3.12 -m venv .venv_train
source .venv_train/bin/activate
pip install --upgrade pip
pip install -r configs/requirements-lerobot.txt

# 3. CPU-only preflight before renting/spending GPU hours
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src"
python3 scripts/check_env.py
python3 scripts/train_act.py --cpu-proof-adaptive-wsd
python3 scripts/train_diffusion.py --cpu-proof-tail
```

<a id="fresh-user-the-causal12-release-candidate-not-the-private-historical-archive"></a>

## 2. Stage Data & Cached ResNet-18 Backbone (No Secrets in Repo)

Use a private authorized causal12 corpus or your independently generated current factory dataset and its actual SHA-256 manifest. Stage on owner-controlled storage before renting compute. Data should be outside the source archive. Example:

```bash
# Set actual locally staged corpus, manifest and expected manifest digest.
: "${DATASET_DIR:?point to complete LeRobot dataset}"
: "${DATA_MANIFEST:?point to verified payload SHA-256 manifest}"
: "${DATA_MANIFEST_SHA:?set reviewed manifest digest}"
printf '%s  %s\n' "$DATA_MANIFEST_SHA" "$DATA_MANIFEST" | sha256sum -c -
export TORCH_HOME="$PWD/cache/torch"
mkdir -p "$TORCH_HOME/hub/checkpoints"
BACKBONE="$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"
# The exact official ImageNet ResNet18 cache is obtained separately under its terms.
printf '%s  %s\n' f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec "$BACKBONE" | sha256sum -c -
```

The authorized causal12 reference payload has manifest SHA `cd84ef06026b45afba90b22b80e85dde5924d9f0de1792b6d1e7852d57d372ad`; see [reproducibility](REPRODUCIBILITY.md). Verify the schema with `scripts/verify_dataset.py --require-causal12-only` or `--require-causal-36d` for a new current export; native train commands recheck data manifest hashes. Exact historical benchmark mode uses a separate protected corpus and is not the default for new data.

Acquire the official TorchVision ResNet18 checkpoint before the offline run if not already cached: confirm the installed `ResNet18_Weights.IMAGENET1K_V1.url`, obtain that exact provider file under applicable terms, and check the SHA above. Do not upload credentials, protected simulator assets or unapproved model/data files.

## 3. Portable Training Commands (Batch / Accum / Draws / VRAM Ceiling)

Always run `--dry-run` first, set explicit `--wall-s` and `--max-total-vram-mib` ceilings (e.g., `20480` on 24 GiB L4, `28672` on 32 GiB RTX 5090, `43008` on 48 GiB L40S), and sync checkpoints persistently.

### A. ACT Adaptive v2 (Portable `E=96`, `1,792,000` Draws / `18,667` Updates)

```bash
# 1. CPU dry-run plan (validates step breakdown 18666*96 + 64 = 1792000 & microbatches [24, 24, 16])
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src" \
  python3 scripts/train_act.py --recipe adaptive_1792k --custom-ablation \
  --dataset-dir "$DATASET_DIR" --sha256-manifest "$DATA_MANIFEST" --backbone-path "$BACKBONE" \
  --output-dir ./outputs/train/act_adaptive_1792k \
  --phys-batch 24 --eff-batch 96 --target-draws 1792000 \
  --precision bf16_fp32loss --kernel-mode fast_equiv --video-backend torchcodec \
  --lr-scale-mode sqrt --workers 8 --prefetch 2 --dry-run

# 2. Live guarded GPU training (RTX 5090 reference: 9,100 MiB peak reserved / 12,104 MiB total on fast_b24_e96 sweep; ~100.5 min)
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src" \
  python3 scripts/train_act.py --recipe adaptive_1792k --custom-ablation \
  --dataset-dir "$DATASET_DIR" --sha256-manifest "$DATA_MANIFEST" \
  --backbone-path "$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth" \
  --output-dir ./outputs/train/act_adaptive_1792k \
  --phys-batch 24 --eff-batch 96 --target-draws 1792000 \
  --milestone-draws 1536000,1792000 \
  --precision bf16_fp32loss --kernel-mode fast_equiv --video-backend torchcodec \
  --lr-scale-mode sqrt --workers 8 --prefetch 2 \
  --wall-s 10800 --max-total-vram-mib 28672 \
  --execute --explicit-go
```

### B. Diffusion Policy (`B=64`, `0 → 12.5K` / `16K→32K` Tail)

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src" \
  python3 scripts/train_diffusion.py --custom-ablation \
  --stage initial_12p5k \
  --dataset-dir "$DATASET_DIR" --sha256-manifest "$DATA_MANIFEST" \
  --backbone-path "$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth" \
  --output-dir ./outputs/train/diffusion_clean100 \
  --batch-size 64 --num-workers 6 \
  --wall-s 7200 --max-total-vram-mib 28672 \
  --execute --explicit-go
```

*(Measured RTX 5090 reference: `18.0–18.5 GiB` peak total VRAM, `~1 h 49 min` cumulative `0 → 32K`.)*

## 4. Exact Full-State Resume (Optimizer, Scheduler, EMA, RNG & Draw Cursor)

Both pipelines refuse silent cross-batch, cross-kernel, cross-precision, or mismatched-LR resume:

- **ACT Adaptive v2 (14-file checkpoint: raw + EMA + `training_state.pt` + `rng_state.pt` + `checkpoint_receipt.json`):** verifies all 14 SHA-256 hashes, 153 AdamW parameter states, `DrawWSDScheduler` (`draws_completed`, `num_updates`), `EMA` (`num_updates`), Python/NumPy/PyTorch/CUDA RNG digest + `next_rng_probe`, and exact `next_ids_head` draw cursor:
  ```bash
  python3 scripts/train_act.py --recipe adaptive_1792k --custom-ablation \
    --start-draws 1536000 --target-draws 1792000 \
    --resume ./outputs/train/act_adaptive_1792k/checkpoints/d1536000_u016000 \
    --output-dir ./outputs/train/act_adaptive_1792k_resumed \
    --phys-batch 24 --eff-batch 96 --precision bf16_fp32loss --kernel-mode fast_equiv \
    --video-backend torchcodec --lr-scale-mode sqrt \
    --dataset-dir "$DATASET_DIR" --sha256-manifest "$DATA_MANIFEST" \
    --backbone-path "$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth" \
    --wall-s 5400 --max-total-vram-mib 28672 --execute --explicit-go
  ```
- **Diffusion Policy:** pass `--stage <next_stage> --source-checkpoint <prior_ckpt>` to fork immutably without hardlinks, preserving optimizer/EMA/RNG state. Resume reads the saved dataset root, so keep the same dataset path across sessions; moving a checkpoint alone to another path or host is not sufficient. A changed data path requires an independently verified relocation recipe.

## 5. Portable Selection & Closed-Loop Evaluation Binding

After running `dev4`/`dev8`/`dev12` evaluations on your GPU host:

```bash
# Exposure-aware adaptive selector (emits portable paths relative to --evidence-root)
python3 scripts/select_act_locked40.py --mode adaptive \
  --evidence-root ./outputs/eval_evidence \
  --adaptive-candidate ./outputs/eval_evidence/ckpt_1536k ema ./outputs/eval_evidence/dev8_1536k.json ./outputs/eval_evidence/dev8_1536k_exit.json \
  --adaptive-candidate ./outputs/eval_evidence/ckpt_1792k ema ./outputs/eval_evidence/dev8_1792k.json ./outputs/eval_evidence/dev8_1792k_exit.json \
  --out ./outputs/eval_evidence/selection_adaptive_dev8.json

# Official adaptive locked40 selection requires actual independent dev8 evidence
python3 scripts/eval_closed_loop.py --policy-type act --split locked40 \
  --checkpoint-dir ./outputs/eval_evidence/ckpt_1792k/pretrained_model_ema \
  --dtype float32 --execution-horizon 8 --flow-seed 0 \
  --act-selection ./outputs/eval_evidence/selection_adaptive_dev8.json \
  --act-evidence-root ./outputs/eval_evidence \
  --act-selection-sha256 <SELECTION_SHA256> --plan-only
# (Pass --unselected-diagnostic strictly for non-official diagnostic runs.)
```

## 6. Cost Caps, Persistent Checkpoint Return & Automatic Deallocate

Set provider billing alerts/budget caps **before** provisioning. The following is a guest-side best-effort checkpoint/log backup example, NOT an independently durable provider owner/watchdog. Use only a completed immutable checkpoint or an owner-reviewed safe backup set. In particular guest shutdown does not guarantee cloud instance, disk, or IP billing ends, nor does a shell trap survive runtime loss/SIGKILL. Add a separately retained provider-side bounded owner and verify actual deletion and billing independently:

```bash
#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BUCKET="gs://<YOUR_BUCKET>/so101"
export RUN_OUT="$PWD/outputs/train/act_adaptive_1792k"

sync_and_stop() {
  local rc=$?
  gcloud storage rsync -r "$RUN_OUT" "$BUCKET/runs/$(basename "$RUN_OUT")" || true
  if [[ "${AUTO_SHUTDOWN:-0}" == "1" ]]; then
    sudo shutdown -h now || true
  fi
  exit "$rc"
}
trap sync_and_stop EXIT

# Run scripts/train_act.py or scripts/train_diffusion.py with explicit --wall-s and --max-total-vram-mib
```

After downloading checkpoints locally, generate and verify a portable SHA-256 export manifest (zero credentials, zero personal paths):

```bash
python3 scripts/export_checkpoint_bundle.py \
  --policy-type act \
  --checkpoint-dir ./local_ckpt/pretrained_model_ema \
  --out-manifest ./local_ckpt_export_manifest.json
```

**Shutdown checklist:** verify the VM/instance shows `TERMINATED` / deleted in your cloud console (spot/preemptible disks can continue billing if left attached). Never commit cloud credentials, tokens, bucket IDs, or private paths.

## 7. Storage & Non-Binding Reference Budgets

- **Disk:** `~10–25 GiB` for `clean100` + cached backbone + venv + single EMA export; allocate `~50–100 GiB` persistent disk for multi-milestone full-state resume checkpoints.
- **Measured Single RTX 5090 Reference (NOT guaranteed on L4/A100/H100):**
  - Diffusion `0 → 32K` (`B=64`): `~1 h 49 min`, `18.0–18.5 GiB` peak total VRAM.
  - ACT Adaptive v2 `0 → 1.792M` draws (`24×4=96`, `fast_equiv`, `bf16_fp32loss`): `~100.5 min`, `9,100 MiB` peak reserved (`12,104 MiB` peak total on the `fast_b24_e96` capacity row).
