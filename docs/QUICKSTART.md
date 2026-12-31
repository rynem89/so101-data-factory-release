# Quickstart

> [← Back to README](../README.md) · [Tasks & Media](TASKS_AND_DEMO_WORKFLOW.md) · [Environment](ENVIRONMENT.md) · [SO-101 Calibration](SO101_HARDWARE_AND_SIM_CALIBRATION.md)

Go from a fresh checkout to viewing scenes, generating 10 clean demos, exporting **[LeRobot v3](https://huggingface.co/docs/lerobot/)** data, training a policy, and evaluating across all four rigid tasks (`handover`, `stack`, `sorting`, `box`).

**Upstream stack:** [Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [Isaac Lab 3.1](https://github.com/isaac-sim/IsaacLab) · [Newton 1.9](https://github.com/newton-physics/newton) · [LeRobot v0.7.1](https://github.com/huggingface/lerobot)

---

## Install (CPU First)

Requires Python 3.12, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` / `ffprobe`. Keep `.venv-sim` and `.venv-train` separate because their PyTorch versions differ.

### Ubuntu Linux (Verified)

```bash
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory && cd so101-data-factory
uv venv --python 3.12 .venv-cpu && source .venv-cpu/bin/activate && uv pip install -e ".[dev]"
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python scripts/so101_factory.py doctor && python scripts/factory.py list
```

### Windows 11 Native (Partially Tested — Stack/CUDA/Studio Verified; Sim & 8 GB Training Qualification In Progress)

See **[Windows 11 Laptop Qualification Guide](WINDOWS11_LAPTOP_QUALIFICATION.md)** for full PowerShell steps, driver KB5074109 Vulkan advisory (`R580 >= 582.41` or `R595 >= 595.97`), and Windows Long Paths check. Always pass `--no-config` to `uv` so `.venv-sim` (`cu130`, `torch==2.11.0`) and `.venv-train` (`cu132`, `torch==2.15.0`) stay isolated:

```powershell
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory; cd so101-data-factory
uv venv --python 3.12 .venv-cpu; uv --no-config pip install --python .\.venv-cpu\Scripts\python.exe -e ".[dev]"
$env:PYTHONPATH="$PWD\src"; $env:CUDA_VISIBLE_DEVICES=""; .\.venv-cpu\Scripts\python.exe scripts\check_env.py; .\.venv-cpu\Scripts\python.exe scripts\factory.py list

# Simulation environment (.venv-sim, cu130 / torch==2.11.0)
uv venv --python 3.12 .venv-sim
uv --no-config pip install --python .\.venv-sim\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 -r configs\requirements-sim.txt -e .

# Training environment (.venv-train, cu132 / torch==2.15.0)
uv venv --python 3.12 .venv-train
uv --no-config pip install --python .\.venv-train\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu132 -r configs\requirements-lerobot.txt "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" -e .

# Real CUDA compute check (clear CPU-only env var before GPU work):
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
.\.venv-train\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.ones(2, device='cuda') * 2)"
```

## Install LeRobot v0.7.1 Training Environment

**ACT**, **Diffusion**, and **Cosmos3-Edge** all train via **[LeRobot v0.7.1](https://github.com/huggingface/lerobot) (`lerobot-train`)** on the exact same LeRobot v3 export from Step 4. Create a separate `.venv-train` virtualenv (isolated from Isaac Lab 3.1's PyTorch/NumPy/PyArrow pins):

```bash
uv venv --python 3.12 .venv-train && source .venv-train/bin/activate
uv pip install -r configs/requirements-lerobot.txt
uv pip install "peft>=0.14.0" && uv pip install -e .
hf auth login   # needed for private HF repos or pretrained base weights
```

Verify: `python -c "import lerobot, torch, peft; print(lerobot.__version__, torch.__version__)"` and `python scripts/check_env.py` (includes a synthetic `480×480@20` H.264 encode/decode probe). On **Windows 11**, upstream TorchCodec requires **FFmpeg 9.1 Full Shared** (or FFmpeg 4–9 Full Shared) DLLs (`avcodec-*.dll`, `avformat-*.dll`, `avutil-*.dll`) **FIRST on `PATH`** ahead of any Essentials build — run `scripts\check_env.py` in **both** `.venv-cpu` and `.venv-train` (see [Windows 11 Laptop Qualification Guide](WINDOWS11_LAPTOP_QUALIFICATION.md#1-driver-long-paths--prerequisite-check)). If shared DLLs are unavailable, pass `--video-backend pyav` to `factory.py train --model act` (or `--dataset.video_backend=pyav` for SmolVLA/Diffusion).

---

## Step 1 — Inspect Environment (`view`)
Check object poses and cameras (`perspective`, `overview`, `left_wrist`, `right_wrist`) with zero physics stepping. → [GUI Preview](GUI_PREVIEW.md)

```bash
python scripts/factory.py view --task handover --view overview    --seed 991100 --python "$SIM_PY" --out outputs/view_handover --check
python scripts/factory.py view --task stack    --view perspective --seed 991050 --python "$SIM_PY" --out outputs/view_stack --check
python scripts/factory.py view --task sorting  --view left_wrist  --seed 996800 --python "$SIM_PY" --out outputs/view_sort --check
python scripts/factory.py view --task box      --view right_wrist --seed 0      --python "$SIM_PY" --out outputs/view_box --check
```

## Step 2 — Run 1 Expert Demo (`expert`)
Plan, certify, and render 1 demo at any seed (or `--seed random`). → [How the Expert Works](EXPERT_AND_SCHEDULEGEN.md) · [Build Your Own](BUILD_YOUR_OWN.md)

```bash
python scripts/factory.py expert --task handover --seed 985100 --python "$SIM_PY" --out outputs/handover_ep1 --check
# Replace --check with --execute --explicit-go to run on GPU (--gui is handover-only).
```

## Step 3 — Multiply Clean Demos with ScheduleGen (`generate`)
Run multi-seed randomized clean generation headless. **Use clean demos (`--category normal`) by default.** → [ScheduleGen & Hardware Scaling Table](EXPERT_AND_SCHEDULEGEN.md#schedulegen-multiplying-clean-demos-across-seeds) · [Corrective Demos (handover-only)](CORRECTIVE_DEMONSTRATIONS.md)

```bash
python scripts/factory.py generate --task handover --count 10 --workers 4 --seed 985200 --render --python "$SIM_PY" --out outputs/handover_10 --check
python scripts/factory.py generate --task stack    --count 10 --workers 4 --seed 992000 --render --python "$SIM_PY" --out outputs/stack_10 --check
python scripts/factory.py generate --task sorting  --count 10 --workers 4 --seed 997300 --render --python "$SIM_PY" --out outputs/sorting_10 --check
python scripts/factory.py generate --task box      --count 10 --workers 2 --seed 1      --render --python "$SIM_PY" --out outputs/box_10 --check
```

## Step 4 — Export & Verify LeRobot v3 (`export`)
`--render` above exports automatically to `<out>/dataset/lerobot_v3_dataset` (or `<out>/export/dataset` for `box`). Exact task prompts live in `meta/tasks.parquet` — see the [Data & Prompt Contract Table](../README.md#step-4--export-to-lerobot-v3-factorypy-export). → [Data & Clean100](DATA_AND_CLEAN100.md)

```bash
python scripts/factory.py export --task handover --format lerobot --source-run outputs/handover_10 --python "$SIM_PY" --out outputs/handover_export --check
python scripts/factory.py export --task handover --format verify  --source-run outputs/handover_10 --check
python scripts/factory.py view   --task handover --mode recorded  --dataset outputs/handover_10/dataset/lerobot_v3_dataset --out outputs/preview.html --execute --explicit-go
```

## Step 5 — Train Policies (`train`)
All 4 tasks share the same `3 × 480×480 @ 20 Hz` + `12D` state/action schema. → [Training Recipes & GPU Table](TRAINING_RECIPES.md) · [Cosmos3-Edge](COSMOS3_EDGE_RANK32.md) · [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md)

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

## Step 6 — Evaluate (`evaluate`)
Start on `dev4`/`dev8`, then run the 40-seed `locked40` cohort (`20` nominal + `20` randomized) on `handover`. → [Evaluation & Results (plus wiring `stack`/`sorting`/`box`)](EVALUATION_AND_RESULTS.md)

```bash
python scripts/factory.py evaluate --task handover --model cosmos --split locked40 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" \
  --checkpoint /path/to/ema_bundle --dataset /path/to/clean100 \
  --hub-cache /path/to/hf/hub --record-videos failed --out outputs/eval_cosmos_40 --check

# Inspect all 40 per-seed outcomes, recipe card, and recorded videos
python scripts/factory.py studio --runs-dir outputs/eval_cosmos_40 --videos-dir outputs/eval_cosmos_40/videos
```

[← Back to README](../README.md) · [Documentation index](README.md)
