# Training Recipes: ACT, Diffusion & Cosmos3-Edge

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Cosmos3-Edge Deep Dive](COSMOS3_EDGE_RANK32.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md) · [Hardware & Performance](HARDWARE_AND_PERFORMANCE.md) · [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md)

**ACT**, **Diffusion**, and **Cosmos3-Edge** all train via **[LeRobot v0.7.1](https://github.com/huggingface/lerobot) (`lerobot-train`)** on the exact same **LeRobot v3** dataset exported by `scripts/factory.py export`.

---

## LeRobot v0.7.1 Training Environment Setup

Keep the training environment (`.venv-train`, PyTorch 2.15 + `lerobot==0.7.1`) **separate** from the Isaac Lab 3.1 simulator environment (`.venv-sim`) because their PyTorch, NumPy, and PyArrow versions differ.

```bash
# Create an isolated Python 3.12 training environment
uv venv --python 3.12 .venv-train
source .venv-train/bin/activate

# Install pinned LeRobot v0.7.1 dependencies (includes torchcodec & Hugging Face Hub)
uv pip install -r configs/requirements-lerobot.txt

# Install PEFT for LoRA fine-tuning (Cosmos3-Edge / GR00T) and editable package
uv pip install "peft>=0.14.0"
uv pip install -e .

# Authenticate with Hugging Face for private datasets/models or pretrained base weights
hf auth login
```

Verify your install: `python -c "import lerobot, torch, peft, torchcodec; print(lerobot.__version__, torch.__version__)"`.

> **VLAs (GR00T N1.7, π0.5, X-VLA):** Vision-Language-Action models consume the **exact same LeRobot v3 export** (`3 × 480×480` RGB @ 20 Hz + `12D` state/action + `meta/tasks.parquet` prompt). Adapter recipes and benchmarks are actively in progress — see [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md).

---

## 1. Side-by-Side Architecture & Benchmark Comparison (`Clean100`, `locked40`, SIM)

All three policies read **3 synchronized `480×480 @ 20 Hz` RGB cameras** (`overview`, `left_wrist`, `right_wrist`) + **measured `12D` joint state (radians)** and predict **`12D` absolute joint-target actions** (executing `H=8` steps = `400 ms` per chunk).

| Policy | Architecture | Params (Trainable) | `n_obs` / Chunk / Exec | Exposure | `RW1650+retreat` / `Strict1050` |
|---|---|---:|---|---|---:|
| **ACT Adaptive v2 EMA** | Shared ResNet-18 + Transformer CVAE | `51.57M` | `1` / `H=30` / `H=8` | `1.792M` draws (`22.5` passes, `18,667` updates) | **`20/40`** / **`18/40`** |
| **Diffusion H32 EMA** | 3× ResNet-18 + 1D U-Net (DDIM `100→10`) | `293.05M` | `2` / `H=32` / `H=8` | `1.792M` draws (`21.9` passes, `28,000` updates) | **`28/40`** / **`28/40`** |
| **Cosmos3-Edge R32 EMA** | 4.6B WAM + LoRA `r=32` + 5 action tensors | `21.30M` (adapter) | `1` + text / `H=16` / `H=8` | **`~256K` draws (`3.37` passes, `32,000` updates)** | **`29/40`** / **`28/40`** |

Measured RTX 5090 **policy-only** latency (`400 ms` `H=8` budget; full table in [Evaluation & Results](EVALUATION_AND_RESULTS.md#policy-only-latency--smoothness-rtx-5090-4-shared-seeds)):
- **ACT Adaptive v2 (`fp32`):** **`21.50 ms` mean / `22.03 ms` p95** (`0.05×` budget — real-time)
- **Diffusion H32 (`bf16`):** **`56.51 ms` mean / `63.60 ms` p95** (`0.14×` budget — real-time; prior 40-seed run mean `276.14 ms`)
- **Cosmos3-Edge R32 (`bf16`):** **`648.97 ms` mean / `776.32 ms` p95** (`1.62×` budget; prior 40-seed run mean `~6.0 s`)

---

## 2. ACT Adaptive v2 (`51.6M`) — Why Naive ACT Scored `0/40` & How We Fixed It

- **Architecture:** Shared ImageNet ResNet-18 visual backbone + CVAE (`latent=32`, `KL=10.0`) + Transformer encoder/decoder (`d=512, h=8, ff=3200`), predicting `chunk_size=30` and executing `H=8`. No language prompt.
- **Why legacy ACT scored `0/40`:** Training under pure BF16 caused **negative KL loss cancellation** (`256K` draws, `B=8`), collapsing policy learning to `0/40` on `locked40`.
- **What fixed it to `20/40` RW (`18/40` strict):**
  1. **`bf16_fp32loss`:** compute KL + L1 losses strictly in FP32 (`min_kld_loss=4.214e-05`, zero negative losses).
  2. **`torchcodec` + `fast_equiv` (`workers=8`):** eliminated video-decode stalls (`~100.5 min` for `1.792M` draws, `~9.1 GiB` peak reserved).
  3. **Larger effective batch (`24×4=96`) + draw-indexed WSD LR schedule:** `sqrt` LR scaling (`lr_main=6.124e-5`, `lr_backbone=1.225e-5`, warmup `32K` / stable `1504K` / decay `512K`).
  4. **EMA (`decay=0.9985`):** stabilized rollout checkpoints; selected on disjoint **`dev8`**.
- **What breaks if changed:** Reverting to pure BF16 loss re-introduces negative KL collapse. Increasing physical batch beyond `24` can starve video decoding without extra CPU workers. Do not enable `temporal_ensemble_coeff` without re-evaluating against the `H=8` baseline.
- **Private HF model:** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema)

---

## 3. Diffusion Policy H32 (`293.1M`) — Real-Time Smoothness Leader

- **Architecture:** Three **separate** ResNet-18 encoders (`SpatialSoftmax(32)`) + temporal 1D U-Net (`[512, 1024, 2048]`) trained with DDIM denoising (`100` train steps → `10` inference steps). Conditions on `n_obs=2` recent frames and `2×12D` measured state, predicting `horizon=32` and executing `H=8`. No language prompt.
- **Why it hit `28/40` RW (`28/40` strict) at real-time speed:** Multi-view independent visual encoders + two-frame velocity context gave smooth, multimodal action chunks (`5.85 rad/s²` mean acc, `205.30 rad/s³` mean jerk, `1.25×` chunk-boundary jump ratio) while running in **`56.51 ms` mean / `63.60 ms` p95** (`0.14×` of the `400 ms` `H=8` chunk budget).
- **Training recipe:** `B=64 × 1`, `bf16`, EMA, `seed=1000`, staged continuation `initial_12p5k → cont_16k → tail_32k` (`~94 min` cumulative to 28K, `~18.5 GiB` peak VRAM on RTX 5090).
- **What breaks if changed:** Fine-tuning on small off-center/corrective shards **drifts ResNet-18 BatchNorm running stats** (`60` BN layers / `180` buffers), regressing `dev8` from `6/8` → `3–4/8`. Always freeze BN stats for small fine-tunes. Also preserve `flow_seed=0` and the saved normalizer tensors.
- **Private HF model:** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema)

---

## 4. Cosmos3-Edge LoRA R32 (`21.3M` Trainable) — Sample-Efficiency Leader

Full deep-dive: **[docs/COSMOS3_EDGE_RANK32.md](COSMOS3_EDGE_RANK32.md)**.

- **Architecture:** Pretrained `lerobot/Cosmos3-Edge` (4.6B World-Action Model) with `load_action_modules=false` + 5 full-trained action projection tensors (`action2llm`, `llm2action`, `action_modality_embed` = `8.46M` params) + LoRA `r=32, α=64, dropout=0` on 112 generation attention projections (`12.85M` params) = **`21.30M` trainable params**.
- **Why it hit `29/40` RW (`28/40` strict) on `~256K` draws (`3.37` passes):**
  - Pretrained video-action priors cut sample requirements by **`~7×`** vs training ResNet-18 policies from scratch (`~256K` vs `1.792M` draws).
  - `drop_n_last_frames=65` + idle masking (`min_streak=18`) removed parked end-of-episode frames so updates focus on active manipulation.
  - Power-EMA (`sigma_rel=0.1`) + exact handover task prompt.
- **Trade-off & what breaks:** Higher inference latency (`648.97 ms` mean / `776.32 ms` p95 on RTX 5090 at `H=8`; prior 40-seed batch run `~6 s`) requires chunk buffering or fewer UniPC steps for real-time 20 Hz. Changing LoRA rank, dropping the saved processor, or altering the task prompt breaks inference/resume.
- **Private HF adapter:** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema)

---

## 5. GPU Hardware Training Table (`--data-profile fresh`)

*RTX 5090 (32 GB) numbers are measured reference configurations; other rows are candidate starting points.*

| GPU Class | VRAM | ACT (`phys × accum`) | Diffusion (`batch`) | Cosmos3-Edge (`phys × accum`) | Precision / Adaptation |
|---|---:|---|---|---|---|
| **RTX 3090** | 24 GB | `16 × 6` (eff `96`) | `32`–`48` (accum `2` if needed) | `2 × 4` (eff `8`) | BF16 (+ FP32 loss for ACT) · LoRA r32 / EMA |
| **RTX 4090** | 24 GB | `24 × 4` (eff `96`) | `48`–`64` | `2 × 4`–`4 × 2` (eff `8`) | BF16 (+ FP32 loss for ACT) · LoRA r32 / EMA |
| **RTX 5090** | 32 GB | **`24 × 4`** (`~9.1 GiB`) | **`64 × 1`** (`~18.5 GiB`) | **`4 × 2`** (**reference**) | BF16 (+ FP32 loss for ACT) · LoRA r32 / PowerEMA |
| **A100 40–80 GB** | 40–80 GB | `32 × 3` / `48 × 2` | `64 × 1`+ | `4 × 2` / `8 × 1` | BF16 (+ FP32 loss for ACT) · LoRA r32 / PowerEMA |

---

## 6. Copy-Paste Training Commands (`factory.py train`)

Use the unified CLI for fresh training across all four tasks (`handover`, `stack`, `sorting`, `box`). Replace `--check` with `--execute --explicit-go` when ready to run on GPU.

```bash
# ACT (Adaptive v2)
python scripts/factory.py train --task handover --model act --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --out outputs/act_run --check

# Diffusion (EMA)
python scripts/factory.py train --task stack --model diffusion --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --out outputs/diff_run --check

# Cosmos3-Edge rank32 (LoRA + action heads)
python scripts/factory.py train --task sorting --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache /path/to/hf/hub --updates 1000 --save-every-applied 500 \
  --cpu-receipt outputs/cosmos_cpu.json --out outputs/cosmos_run --check
```

<details>
<summary>Advanced: direct low-level trainer commands (<code>lerobot-train</code> / custom batch / continuation)</summary>

See [Factory CLI](FACTORY_CLI.md) and [Cosmos3-Edge Rank32](COSMOS3_EDGE_RANK32.md) for full flag definitions.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_act.py --recipe adaptive_1792k --custom-ablation \
  --dataset-dir "$DATA" --sha256-manifest "$MANIFEST" --backbone-path "$BACKBONE" \
  --output-dir "$ACT_OUT" --phys-batch 24 --eff-batch 96 --target-draws 1792000 \
  --milestone-draws 1536000,1792000 --precision bf16_fp32loss --kernel-mode fast_equiv \
  --video-backend torchcodec --lr-scale-mode sqrt --workers 8 --prefetch 2 --dry-run
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_diffusion.py --stage initial_12p5k --custom-ablation \
  --dataset-dir "$DATA" --sha256-manifest "$MANIFEST" --backbone-path "$BACKBONE" \
  --output-dir "$DIFF_OUT" --batch-size 64 --num-workers 6 --dry-run
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" \
  --hub-cache "$HUB" --out "$COSMOS_OUT" --mode cpu-preflight --cpu-receipt "$CPU_RECEIPT"
```

Reference hyperparameter JSONs: [ACT adaptive](../configs/act_adaptive_1792k_clean100.json), [Diffusion](../configs/diffusion_clean100.json), [Cosmos R32](../configs/cosmos_rank32_clean100.json).
</details>

### Private Hugging Face Datasets & Models
- **Clean100 dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Corrective80 dataset (separate recovery corpus):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12)
- **Cosmos3-Edge R32 EMA adapter:** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema)
- **Diffusion H32 EMA:** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema)
- **ACT Adaptive v2 EMA:** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema)

[← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md)
