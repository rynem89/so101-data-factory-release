# Quickstart — Linear 7-Step Flow & Self-Contained `handover` Walkthroughs

> [← Back to README](../README.md) · [Tasks & Media](TASKS_AND_DEMO_WORKFLOW.md) · [Environment](ENVIRONMENT.md) · [Assets & Licenses](ASSETS_AND_LICENSES.md) · [Eval Studio](EVAL_STUDIO.md)

Go from a fresh clone to inspecting scenes, generating clean demonstrations, exporting **[LeRobot v3](https://huggingface.co/docs/lerobot/)**, training any of the 5 supported models, evaluating closed-loop, and browsing results in Eval Studio (`view → expert → generate → export → train → evaluate → studio`).

**Upstream stack:** [Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [Isaac Lab 3.1](https://github.com/isaac-sim/IsaacLab) · [Newton 1.9](https://github.com/newton-physics/newton) · [LeRobot v0.7.1](https://github.com/huggingface/lerobot)

> **Flag semantics:** Every `scripts/factory.py` command prints a dry-run JSON plan by default. **`--check`** runs a **CPU-only preflight** (zero GPU). **`--execute --explicit-go`** launches the **live guarded GPU job**. Always clear `CUDA_VISIBLE_DEVICES` before GPU commands.

---

## Self-Contained `handover` Walkthrough — Ubuntu Linux

Verified reference baseline: Ubuntu x86_64, RTX 5090 (32 GiB). Every variable is defined explicitly before use:

```bash
# 0. Clone & create isolated environments (Python 3.12, uv, ffmpeg/ffprobe required)
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory && cd so101-data-factory
uv venv --python 3.12 .venv-cpu && uv --no-config pip install --python .venv-cpu/bin/python -e ".[dev]"
uv venv --python 3.12 .venv-sim && uv --no-config pip install --python .venv-sim/bin/python --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 -r configs/requirements-sim.txt -e .
uv venv --python 3.12 .venv-train && uv --no-config pip install --python .venv-train/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu132 -r configs/requirements-lerobot.txt "peft>=0.14.0" -e .

export CPU_PY="$PWD/.venv-cpu/bin/python"
export SIM_PY="$PWD/.venv-sim/bin/python"
export TRAIN_PY="$PWD/.venv-train/bin/python"
export PYTHONPATH="$PWD/src"
export SO101_ASSET_ROOT="/path/to/portable_dual_assets"   # 21-file Apache-2.0 RobotStudio bundle (75.41 MiB)
export BACKBONE="/path/to/resnet18-f37072fd.pth"          # Needed only for ACT / Diffusion

# CPU environment check & verify 21-dependency robot bundle against producer-pinned digest
CUDA_VISIBLE_DEVICES="" "$CPU_PY" scripts/check_env.py
CUDA_VISIBLE_DEVICES="" "$CPU_PY" scripts/prepare_portable_dual_assets.py --verify-bundle "$SO101_ASSET_ROOT"
# (Optional opt-in bootstrap if an authorized HF asset pack is provided:)
# "$CPU_PY" scripts/prepare_portable_dual_assets.py --bootstrap-hf <owner/so101-portable-dual-assets> --out-dir "$SO101_ASSET_ROOT"

# 1. Inspect static scene (CPU preflight -> live GPU window)
unset CUDA_VISIBLE_DEVICES
"$CPU_PY" scripts/factory.py view --task handover --view overview --seed 991100 --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/view_handover --check
"$CPU_PY" scripts/factory.py view --task handover --view overview --seed 991100 --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/view_handover --execute --explicit-go

# 2. Run 1 expert demo (CPU preflight -> live GPU run)
"$CPU_PY" scripts/factory.py expert --task handover --seed 985100 --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/handover_ep1 --check
"$CPU_PY" scripts/factory.py expert --task handover --seed 985100 --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/handover_ep1 --execute --explicit-go

# 3. Generate 10 randomized clean demos + auto-export LeRobot v3
"$CPU_PY" scripts/factory.py generate --task handover --count 10 --workers 4 --seed 985200 --render --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/handover_10 --check
"$CPU_PY" scripts/factory.py generate --task handover --count 10 --workers 4 --seed 985200 --render --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/handover_10 --execute --explicit-go

# 4. Verify LeRobot v3 export (CPU-only)
export DATA="$PWD/outputs/handover_10/dataset/lerobot_v3_dataset"
export MANIFEST="$PWD/outputs/handover_10/dataset/sha256_manifest.json"
export SHA="$(sha256sum "$MANIFEST" | cut -d' ' -f1)"
CUDA_VISIBLE_DEVICES="" "$CPU_PY" scripts/factory.py export --task handover --format verify --source-run outputs/handover_10 --check

# 5. Train ACT Adaptive v2 on fresh data (replace --check with --execute --explicit-go for GPU)
"$CPU_PY" scripts/factory.py train --task handover --model act --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone "$BACKBONE" --video-backend torchcodec --out outputs/act_handover_10 --check

# 6. Evaluate checkpoint on dev4 (saving failing rollout MP4s for visual inspection)
"$CPU_PY" scripts/factory.py evaluate --task handover --model act --split dev4 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --asset-root "$SO101_ASSET_ROOT" \
  --checkpoint outputs/act_handover_10/pretrained_model_ema --record-videos failed --out outputs/eval_act_dev4 --check

# 7. Inspect results, 40-seed chips, recipe cards & videos in Eval Studio v3.1 (CPU-only, zero Node.js)
CUDA_VISIBLE_DEVICES="" "$CPU_PY" scripts/factory.py studio --runs-dir outputs/eval_act_dev4 --videos-dir outputs/eval_act_dev4/videos --host 127.0.0.1 --port 8420
```

---

## Self-Contained `handover` Walkthrough — Windows 11 PowerShell

> **Status: HOLD — awaiting post-P0 laptop retest** (`RTX 4070 8 GB`). Check NVIDIA driver `R580 >= 582.41` or `R595 >= 595.97` (KB5074109 Vulkan stability), `LongPathsEnabled=1`, and put **FFmpeg Full Shared** `bin\` first on `PATH` (or use `--video-backend pyav`). See **[Windows 11 Laptop Qualification Guide](WINDOWS11_LAPTOP_QUALIFICATION.md)** for full diagnostics.

```powershell
# 0. Clone & create isolated environments (ALWAYS pass --no-config to uv)
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory; cd so101-data-factory
uv venv --python 3.12 .venv-cpu
uv --no-config pip install --python .\.venv-cpu\Scripts\python.exe -e ".[dev]"
uv venv --python 3.12 .venv-sim
uv --no-config pip install --python .\.venv-sim\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 -r configs\requirements-sim.txt -e .
uv venv --python 3.12 .venv-train
uv --no-config pip install --python .\.venv-train\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu132 -r configs\requirements-lerobot.txt "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" "peft>=0.14.0" -e .

$CPU_PY = "$PWD\.venv-cpu\Scripts\python.exe"
$SIM_PY = "$PWD\.venv-sim\Scripts\python.exe"
$TRAIN_PY = "$PWD\.venv-train\Scripts\python.exe"
$env:PYTHONPATH = "$PWD\src"
$env:SO101_ASSET_ROOT = "C:\robotics\portable_dual_assets"

# CPU environment check & verify 21-dependency bundle against producer-pinned digest
$env:CUDA_VISIBLE_DEVICES = ""
& $CPU_PY scripts\check_env.py
& $TRAIN_PY scripts\check_env.py
& $CPU_PY scripts\prepare_portable_dual_assets.py --verify-bundle $env:SO101_ASSET_ROOT

# Clear CPU-only guard & verify real CUDA compute in .venv-train
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
& $TRAIN_PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.ones(2, device='cuda') * 2)"

# 1. Inspect static scene (CPU preflight -> live GPU with laptop_8gb profile)
& $CPU_PY scripts\factory.py view --task handover --profile laptop_8gb --view overview --seed 991100 --python $SIM_PY --asset-root $env:SO101_ASSET_ROOT --out outputs\win_view --check
& $CPU_PY scripts\factory.py view --task handover --profile laptop_8gb --view overview --seed 991100 --python $SIM_PY --asset-root $env:SO101_ASSET_ROOT --out outputs\win_view --execute --explicit-go

# 2. Run 1 expert demo & 3. Generate 5 clean demos + auto-export LeRobot v3
& $CPU_PY scripts\factory.py expert --task handover --profile laptop_8gb --seed 985100 --python $SIM_PY --asset-root $env:SO101_ASSET_ROOT --out outputs\win_ep1 --check
& $CPU_PY scripts\factory.py generate --task handover --profile laptop_8gb --count 5 --seed 985200 --render --python $SIM_PY --asset-root $env:SO101_ASSET_ROOT --out outputs\win_handover_5 --check

# 4. Verify export (CPU-only)
$DATA = "$PWD\outputs\win_handover_5\dataset\lerobot_v3_dataset"
$MANIFEST = "$PWD\outputs\win_handover_5\dataset\sha256_manifest.json"
$SHA = (Get-FileHash $MANIFEST -Algorithm SHA256).Hash.ToLower()
& $CPU_PY scripts\factory.py export --task handover --format verify --source-run outputs\win_handover_5 --check

# 5. Bounded 50-update 8 GB SmolVLA training probe (B8x2=16, PyAV fallback; Diffusion is HOLD on laptop_8gb)
& $CPU_PY scripts\factory.py train --task handover --model smolvla --profile laptop_8gb --max-updates 50 --video-backend pyav --lerobot-python $TRAIN_PY --dataset $DATA --repo-id local/so101-win --out outputs\win_smolvla_probe --check

# 6. N=1 sequential evaluation & 7. Native Eval Studio v3.1 (zero Node.js)
& $CPU_PY scripts\factory.py evaluate --task handover --model act --split dev4 --profile laptop_8gb --python $SIM_PY --lerobot-python $TRAIN_PY --asset-root $env:SO101_ASSET_ROOT --checkpoint outputs\win_act\pretrained_model_ema --record-videos failed --out outputs\win_eval --check
& $CPU_PY scripts\factory.py studio --host 127.0.0.1 --port 8420
```

---

## Commands for the Other 3 Tasks (`stack`, `sorting`, `box`)

*(Note: 10-demo live GPU reruns for `stack`, `sorting`, and `box` are pending after CPU auto-bundle & FK box-planner fixes. `box` additionally requires `--box-source` / `SO101_BOX_SOURCE` per [Handled Box Source](HANDLED_BOX_SOURCE.md).)*

```bash
"$CPU_PY" scripts/factory.py generate --task stack   --count 10 --workers 4 --seed 992000 --render --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/stack_10 --check
"$CPU_PY" scripts/factory.py generate --task sorting --count 10 --workers 4 --seed 997300 --render --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --out outputs/sorting_10 --check
"$CPU_PY" scripts/factory.py generate --task box     --count 10 --workers 2 --seed 1      --render --python "$SIM_PY" --asset-root "$SO101_ASSET_ROOT" --box-source "$SO101_BOX_SOURCE" --out outputs/box_10 --check
```

---

## Install Note: LeRobot v0.7.1 & Hugging Face Auth

- **All 5 supported models** (**Cosmos3-Edge R32**, **Diffusion H32**, **SmolVLA**, **X-VLA**, **ACT Adaptive v2**) train via `lerobot==0.7.1` inside `.venv-train` on the exact same LeRobot v3 export.
- **`hf auth login`** is only needed temporarily while the 7 review repos remain private (or for gated upstream base models).
- On Windows 11, verify `check_env.py` in **both** `.venv-cpu` (expects `recommended_video_backend: null`) and `.venv-train` (expects `"torchcodec"` or `"pyav"`).

[← Back to README](../README.md) · [Documentation index](README.md)
