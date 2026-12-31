# Windows 11 Native Laptop Qualification Guide (RTX 4070 8 GB)

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Hardware & VRAM Audit](HARDWARE_AND_PERFORMANCE.md) · [Training Recipes](TRAINING_RECIPES.md) · [Eval Studio v3.1](EVAL_STUDIO.md)
>
> **Status: Proposed — Pending physical RTX 4070 8 GB laptop qualification.** Copy-paste **PowerShell** commands for **native Windows 11** (Python 3.12 + `uv`). Zero virtualization layer required.

---

## 1. Driver & Prerequisite Check (Windows 11 KB5074109)

Isaac Lab / OVRTX Vulkan rendering on Windows 11 requires an updated NVIDIA driver:
- **R580 branch:** `>= 582.41`
- **R595 branch:** `>= 595.97`

Verify in PowerShell before creating environments:

```powershell
nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e
```

---

## 2. Clone & Install (Three Separate Virtual Environments)

```powershell
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory
cd so101-data-factory

# 1) CPU environment (planning, verification, Eval Studio v3.1)
uv venv --python 3.12 .venv-cpu
.\.venv-cpu\Scripts\Activate.ps1
uv pip install -e ".[dev]"

# Verify OS, NVIDIA driver advisory, assets, and seed splits
$env:PYTHONPATH = "$PWD\src"
$env:CUDA_VISIBLE_DEVICES = ""
python scripts\check_env.py
python scripts\factory.py list
```

Keep simulation (`.venv-sim`) and training (`.venv-train`) isolated (PyTorch / PyArrow pins differ):

```powershell
# 2) Training environment (LeRobot v0.7.1 — SmolVLA & ACT fit in 8 GB!)
uv venv --python 3.12 .venv-train
.\.venv-train\Scripts\python.exe -m pip install --upgrade pip
uv pip install --python .\.venv-train\Scripts\python.exe -r configs\requirements-lerobot.txt
uv pip install --python .\.venv-train\Scripts\python.exe -e .
```

---

## 3. Scene Inspection & Single Expert Demo (`laptop_8gb` Profile)

Set `$env:SO101_ASSET_ROOT` to your local licensed dual SO-101 USD directory.

```powershell
$env:SO101_ASSET_ROOT = "C:\path\to\so101_dual_assets"
$SIM_PY = "$PWD\.venv-sim\Scripts\python.exe"

# Static 4-camera inspector (zero physics stepping)
python scripts\factory.py view --task handover --view overview --seed 991100 --python $SIM_PY --out outputs\win_view_handover --check

# Run 1 guarded expert demo using laptop_8gb (N=1, 2 CPU workers, 7,168 MiB VRAM cap)
python scripts\factory.py expert --task handover --profile laptop_8gb --seed 985100 --python $SIM_PY --out outputs\win_handover_ep1 --check
```

Replace `--check` with `--execute --explicit-go` after reviewing the preflight JSON.

---

## 4. Generate 5 Clean Demos, Export & Verify LeRobot v3

```powershell
# Clean N=1 generation keeping Stage 1 physics cert & Stage 2 480x480 OVRTX render separated
python scripts\factory.py generate --task handover --profile laptop_8gb --count 5 --seed 985200 --render --python $SIM_PY --out outputs\win_handover_5 --check

# Verify LeRobot v3 dataset integrity on CPU
python scripts\factory.py export --task handover --format verify --source-run outputs\win_handover_5 --check
```

> **If 480×480 OVRTX exceeds 7.1 GiB on your laptop:** lower resolution only as a separately labeled local diagnostic (`--resolution 256x256` CPU-preview / unqualified test). Never mix non-480×480 videos into `Clean100` benchmark comparisons.

---

## 5. 8 GB Policy Training (Keeping Full Effective Batch & Updates)

Use gradient accumulation so effective batch size and optimizer updates match the RTX 5090 reference:

- **SmolVLA (`5.98 GiB` PyTorch measured @ `B16` on 5090 → fits 8 GB comfortably):**
  ```powershell
  .\.venv-train\Scripts\lerobot-train.exe `
    --policy.path=C:\path\to\smolvla_base `
    --policy.n_action_steps=8 --policy.chunk_size=50 `
    --policy.optimizer_lr=1e-4 --policy.scheduler_warmup_steps=1000 `
    --policy.scheduler_decay_steps=32000 --policy.scheduler_decay_lr=2.5e-6 `
    --dataset.root=outputs\win_handover_5\dataset\lerobot_v3_dataset `
    --rename_map='{"observation.images.overview":"observation.images.camera1","observation.images.left_wrist":"observation.images.camera2","observation.images.right_wrist":"observation.images.camera3"}' `
    --batch_size=8 --accelerator.gradient_accumulation.steps=2 `
    --steps=32000 --accelerator.mixed_precision=bf16 `
    --ema.type=power --ema.sigma_rel=0.1 --output_dir=outputs\win_smolvla_32k
  ```
  *(If tight on VRAM, use `--batch_size=4 --accelerator.gradient_accumulation.steps=4` — identical `eff B16`!)*

- **ACT Adaptive v2 (`9,100 MiB` reserved @ `B24×4=96` → fits 8 GB via `B12×8` or `B8×12`):**
  ```powershell
  python scripts\factory.py train --task handover --model act --data-profile fresh `
    --python .\.venv-train\Scripts\python.exe `
    --dataset outputs\win_handover_5\dataset\lerobot_v3_dataset `
    --manifest outputs\win_handover_5\dataset\sha256_manifest.json --manifest-sha <SHA> `
    --backbone C:\path\to\resnet18-f37072fd.pth `
    --phys-batch 8 --eff-batch 96 --workers 4 --out outputs\win_act_8gb --check
  ```

- **Diffusion H32 (`293.1M` params):** static FP32/Adam/EMA state alone is **`~5.86 GiB` before activations** — tight/risky on 8 GB (recommended for `12–16 GB+`).
- **Cosmos3-Edge R32 (`19.72 GiB` PyTorch) & X-VLA (`22.15 GiB` reserved / `25.1 GiB` total):** require `24–32 GB` workstation or cloud A100/G4.

---

## 6. Evaluate with Failed-Seed Video Recording & Open Eval Studio v3.1

```powershell
# Save H.264 rollout videos ONLY for failing seeds into outputs\win_eval\videos\seed_<id>.mp4
python scripts\factory.py evaluate --task handover --model act --split dev4 `
  --checkpoint outputs\win_act_8gb\pretrained_model_ema `
  --lerobot-python .\.venv-train\Scripts\python.exe `
  --python $SIM_PY --record-videos failed --out outputs\win_eval --check

# Inspect all results, per-seed outcomes, and failed videos in browser
python scripts\factory.py studio --runs-dir outputs\win_eval --videos-dir outputs\win_eval\videos --host 127.0.0.1 --port 8420
```

[← Back to README](../README.md) · [Hardware & VRAM Audit](HARDWARE_AND_PERFORMANCE.md)
