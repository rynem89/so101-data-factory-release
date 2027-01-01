# Training Recipes Hub — ACT, Diffusion, Cosmos3-Edge, SmolVLA & X-VLA

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Eval Studio v3](EVAL_STUDIO.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md) · [Hardware & Performance](HARDWARE_AND_PERFORMANCE.md) · [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md)

All five policies consume the **exact same LeRobot v3 dataset** exported by `scripts/factory.py export` (`3 × 480×480 @ 20 Hz` RGB streams + `12D` measured state/action + `meta/tasks.parquet` prompt) and train via **[LeRobot v0.7.1](https://github.com/huggingface/lerobot) (`lerobot-train`)**. *Note: all closed-loop benchmark numbers below are for **`handover`** (`Clean100`, `locked40`, simulation only); `stack`, `sorting`, and `box` have verified data generation/export only.*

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

# All 8 SO-101 Hugging Face repos are public and ungated (no login needed).
# Run .venv-train/bin/hf auth login ONLY if downloading gated upstream third-party base models.
```

Verify your install: `python -c "import lerobot, torch, peft; print(lerobot.__version__, torch.__version__)"` and `python scripts/check_env.py` (tests a synthetic `480×480@20` H.264 encode/decode probe). On **native Windows 11**, TorchCodec requires **FFmpeg 4–9 Full Shared** DLLs (`avcodec-*.dll`, `avformat-*.dll`, `avutil-*.dll`) on `PATH` (not Essentials); otherwise pass `--video-backend pyav` (ACT) or `--dataset.video_backend=pyav` (SmolVLA/Diffusion).

---

## 5-Model Side-by-Side Comparison (`Clean100`, `locked40`, SIM Only)

**Metric Definitions (SIM Only):** **`RW1650` Basket-Placement Success (Primary)** = full pickup, handover, and settled cube in basket within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`RW1650+retreat` (Retreat-Inclusive)** = same basket completion **plus** 3 s resting home dwell. **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`. Click any recipe link to open its architecture diagram, download command, exact `lerobot-train` flags, prompt contract, GPU scaling table, and "What Breaks If Changed" callout.

> **Experimental / Unsupported Data Contracts:** **GR00T N1.7** and **π0.5** are NOT part of the 5 supported models below; see [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md) for experimental CPU-only dataset converter contracts.

| Model & Dedicated Recipe | Architecture | Trainable | Chunk / Exec | Exposure | **`RW1650` Basket (Primary)** | `RW1650+retreat` | `Strict1050` | Latency (`mean`, cohort-labeled) | Train VRAM (PyTorch / Total) | Eval VRAM (w/ Sim) |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---|
| **[Cosmos3-Edge R32 `36K`](recipes/cosmos3_edge.md)** | 4.6B WAM + LoRA `r=32` + 5 action tensors | `21.3M` | `H=16` / `H=8` | **`~288K` (`3.79×`)** | **`36/40` (90.0%)** | `34/40` (85.0%) | **`32/40` (80.0%)** | `615.94 ms` `4-seed` (> `400 ms`) | `19.57 GiB` tail / `19.72 GiB` base | `23.7 GiB` (`24,275 MiB`) |
| **[Diffusion H32 EMA](recipes/diffusion.md)** | 3× ResNet-18 + 1D U-Net (DDIM `100→10`) | `293.1M` | `H=32` / `H=8` | `1.792M` (`21.9×`) | **`28/40` (70.0%)** | `28/40` (70.0%) | **`28/40` (70.0%)** | **`56.51 ms`** `4-seed` (`0.14×`) | *Not rec.* / `18.1 GiB` | `15.3 GiB` |
| **[SmolVLA 32K EMA](recipes/smolvla.md)** | SmolVLM2-500M + Flow-Matching Expert | `~100M` | `H=50` / `H=8` | `512K` (`6.20×`) | **`26/40` (65.0%)** | `26/40` (65.0%) | **`25/40` (62.5%)** | **`89.89 ms`** `locked40` (`0.22×`) | **`5.98 GiB`** / *Not rec.* | **`14.15 GiB`** |
| **[X-VLA v5 12K PowerEMA](recipes/xvla.md)** | 880M Soft-Prompted VLA (`12→20→12`) | `880M` | `H=30` / `H=8` | **`192K` (`2.33×`)** | **`24/40` (60.0%)** | `24/40` (60.0%) | **`24/40` (60.0%)** | **`57.78 ms`** `locked40` (`0.14×`) | `24.14 GiB` alloc / `24.53 GiB` res. (driver total: *Not rec.*) | `16.84 GiB` (`17,247 MiB`) |
| **[ACT Adaptive v2 EMA](recipes/act.md)** | Shared ResNet-18 + CVAE Transformer | `51.6M` | `H=30` / `H=8` | `1.792M` (`22.5×`) | **`20/40` (50.0%)** | `20/40` (50.0%) | **`18/40` (45.0%)** | **`21.50 ms`** `4-seed` (`0.05×`) | **`8.89 GiB`** / `11.8 GiB` | `14.6 GiB` |

*Simulation only — policy-only latency measured on RTX 5090 at `H=8` (`400 ms` chunk budget). Zero simulator FPS benchmarks. RTX 50-series GPUs are **not** required beyond memory/CUDA compatibility. Full **Minimum Tested / Recommended / Untested Candidate** hardware matrix (plus **8 GB** `laptop_8gb` ACT `B8×12`, SmolVLA `B8×2`, and Diffusion H32 `HOLD` — `5.86 GB` decimal / `5.46 GiB` binary static estimate): [Hardware Compatibility Matrix](HARDWARE_AND_PERFORMANCE.md) and [Windows 11 Laptop Guide](WINDOWS11_LAPTOP_QUALIFICATION.md).*

---

## Copy-Paste `factory.py train` Quick Commands

For `handover`, `stack`, `sorting`, and `box` (`--data-profile fresh`). Replace `--check` with `--execute --explicit-go` when ready for GPU.

```bash
# ACT Adaptive v2
python scripts/factory.py train --task handover --model act --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --out outputs/act_run --check

# Diffusion H32 EMA
python scripts/factory.py train --task stack --model diffusion --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --out outputs/diff_run --check

# Cosmos3-Edge R32 LoRA
python scripts/factory.py train --task sorting --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache /path/to/hf/hub --updates 1000 --save-every-applied 500 \
  --cpu-receipt outputs/cosmos_cpu.json --out outputs/cosmos_run --check
```

For **SmolVLA**, use either `factory.py train --model smolvla` (guarded wrapper in `scripts/train_smolvla.py`, supporting `--profile laptop_8gb --max-updates 50 --video-backend pyav`) or the standalone command in [docs/recipes/smolvla.md](recipes/smolvla.md). For **X-VLA** (`action_mode=auto`), open [docs/recipes/xvla.md](recipes/xvla.md). On `--profile laptop_8gb`, **Diffusion H32** is explicitly `HOLD` due to its `293.1M`-param static memory footprint.

## Public Hugging Face Datasets & Models

- **Clean100 dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) (`6bae37894048da30b177a68b61eb9721a7e7a59a`)
- **Corrective80 dataset (separate recovery corpus):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) (`afa009217e98c91b33700ac8cddc23e5b0567a67`)
- **Assets Pack (`portable_dual_assets` + `box` source):** [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) (`1fb06e073937dbce5c363fd9750130aac0e85bff`)
- **Cosmos3-Edge R32 `36K` EMA adapter:** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (`1740283f4fbf3265c88364e99b94faa6b378cabc`)
- **Diffusion H32 EMA:** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) (`8a390a162713dbf36a454667e4373f2839cd2646`)
- **SmolVLA 32K EMA:** [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) (`f8f0f0aeffed32667433155ba3d5aac8e2ec111f`)
- **X-VLA v5 12K PowerEMA:** [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) (`0dee555a42b4fc1a7f7507294572e6ea82b221de`)
- **ACT Adaptive v2 EMA:** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) (`5e8cebc8ce7eda30864365c9883958cfc01ec3af`)

[← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Eval Studio v3](EVAL_STUDIO.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md)
