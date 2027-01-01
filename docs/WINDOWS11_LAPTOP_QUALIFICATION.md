# Windows 11 Native Laptop Qualification Guide (RTX 4070 8 GB)

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Hardware & VRAM Audit](HARDWARE_AND_PERFORMANCE.md) · [Assets & Licenses](ASSETS_AND_LICENSES.md) · [Training Recipes](TRAINING_RECIPES.md) · [Eval Studio v3.1](EVAL_STUDIO.md)
>
> **Status:** **Native Windows 11 (`RTX 4070 8 GB`): CPU tools, Eval Studio, Stage 1 handover physics (`5,185 MiB`), and bounded 8 GB ACT/SmolVLA training verified; Stage 2 full 3-camera rendering experimental (not yet qualified on 32 GB RAM).** Copy-paste **PowerShell** commands for **native Windows 11** (Python 3.12 + `uv`). Note: **WSL2 is CUDA-only** (local `OVRTX` camera rendering is not supported under WSL2).

---

## 1. Driver, Long Paths & Prerequisite Check

Isaac Lab / OVRTX Vulkan rendering on Windows 11 requires an updated NVIDIA driver (**KB5074109 advisory**):
- **R580 branch:** `>= 582.41`
- **R595 branch:** `>= 595.97`

Verify driver, Long Paths, and tools in PowerShell:

```powershell
nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv
Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled
winget install --id astral-sh.uv -e
# Install FFmpeg 9.1 FULL SHARED (NOT Essentials!) so avcodec/avformat/avutil DLLs are on PATH for TorchCodec:
winget install --id Gyan.FFmpeg.Shared -e

# Put Gyan.FFmpeg.Shared\bin FIRST on PATH ahead of any Essentials build (current shell):
$sharedBin = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter "avcodec-*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1).DirectoryName
if ($sharedBin) { $env:PATH = "$sharedBin;$env:PATH" }
# Optional persistent User PATH prepend (restart terminal afterwards):
# [Environment]::SetEnvironmentVariable("Path", "$sharedBin;" + [Environment]::GetEnvironmentVariable("Path", "User"), "User")

# Confirm Full Shared wins PATH precedence (run scripts\check_env.py AFTER creating venvs in Section 2):
where.exe ffmpeg
```

> **FFmpeg Full Shared vs. Essentials:** Upstream TorchCodec requires FFmpeg 4–9 **Full Shared** builds exposing `avcodec-*.dll`, `avformat-*.dll`, and `avutil-*.dll` **first on `PATH`** (`Gyan.FFmpeg.Shared`). Essentials builds lack these DLLs. `scripts\check_env.py` probes both DLL discovery and a synthetic `480×480@20` encode/decode cycle (and fails `ok: false` if a required decode or driver check fails). If TorchCodec DLL loading fails, pass **`--video-backend pyav`** (ACT) or **`--dataset.video_backend=pyav`** (SmolVLA).

If `LongPathsEnabled` is `0`, enable it in an elevated PowerShell:
`Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1`

---

## 2. Clone & Install Three Isolated Virtual Environments (`uv --no-config`)

Always pass **`--no-config`** so `.venv-sim` (`cu130`, `torch==2.11.0`) and `.venv-train` (`cu132`, `torch==2.15.0`) never poison each other with global overrides, and never assume `pip` is seeded inside `uv` venvs:

```powershell
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory
cd so101-data-factory

# 1) CPU environment (planning, verification, Eval Studio v3.1)
uv venv --python 3.12 .venv-cpu
uv --no-config pip install --python .\.venv-cpu\Scripts\python.exe -e ".[dev]"

# Verify OS, driver advisory, Long Paths, LF-exact asset SHA-256, and seed splits
$env:PYTHONPATH = "$PWD\src"
$env:CUDA_VISIBLE_DEVICES = ""
.\.venv-cpu\Scripts\python.exe scripts\check_env.py
.\.venv-cpu\Scripts\python.exe scripts\factory.py list

# 2) Simulation environment (.venv-sim — cu130 / torch==2.11.0)
uv venv --python 3.12 .venv-sim
uv --no-config pip install --python .\.venv-sim\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 -r configs\requirements-sim.txt -e .

# 3) Training environment (.venv-train — cu132 / torch==2.15.0; includes num2words for SmolVLMProcessor)
uv venv --python 3.12 .venv-train
uv --no-config pip install --python .\.venv-train\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu132 -r configs\requirements-lerobot.txt "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" -e .

# Verify TorchCodec / PyAV video decode in .venv-train after venv creation
.\.venv-train\Scripts\python.exe scripts\check_env.py

# Optional: install pytest inside .venv-sim and .venv-train to run the 3-tier test suite
uv --no-config pip install --python .\.venv-sim\Scripts\python.exe pytest
uv --no-config pip install --python .\.venv-train\Scripts\python.exe pytest
```

**3-Tier Pure-CPU Test Split (`CUDA_VISIBLE_DEVICES=""`):**

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
$env:CUDA_VISIBLE_DEVICES = ""
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv-cpu\Scripts\pytest.exe -q -m "not sim_deps and not train_deps"
.\.venv-sim\Scripts\pytest.exe -q -m sim_deps
.\.venv-train\Scripts\pytest.exe -q -m train_deps
```

**Verify real CUDA compute (clear `CUDA_VISIBLE_DEVICES` before GPU work):**

```powershell
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
.\.venv-sim\Scripts\python.exe -c "import torch; print('SIM:', torch.__version__, torch.cuda.is_available(), torch.ones(2, device='cuda') * 2)"
.\.venv-train\Scripts\python.exe -c "import torch; print('TRAIN:', torch.__version__, torch.cuda.is_available(), torch.ones(2, device='cuda') * 2)"
```

---

## 3. Supply or Bootstrap Dual SO-101 Assets

The `portable_dual_assets` bundle (`75.41 MiB`, 21 deps) is excluded from Git for the `< 1 MiB`/file cap — its 19 RobotStudio Standard/SysID USD inputs are **Apache 2.0** with `17` `OmniPBR` prim references and zero `.mdl` shader bytes (see [Assets & Licenses](ASSETS_AND_LICENSES.md)). Either bootstrap directly from the pinned public Hugging Face asset pack **`rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff`** OR verify an existing local copy at `C:\robotics\portable_dual_assets` containing:
- `source_physx_native_hulls_GEOMETRY_ONLY.usd` (`27,855,688` bytes, SHA-256 `0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9`)
- `camera_equipped\robotstudio_camera.usda` (`SHA-256 7b87484c1fb307fc19beffbd3b8e61cb997c6fba12e6bac99d36b01fdeff386b`)
- `camera_equipped\portable_manifest.json` (`SHA-256 046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69`, `21/21` internal hashes verified on Ubuntu)

```powershell
$env:SO101_ASSET_ROOT = "C:\robotics\portable_dual_assets"
# Option A: Bootstrap & auto-verify all 21 dependencies from pinned public HF repo (ungated, no token required)
.\.venv-cpu\Scripts\python.exe scripts\prepare_portable_dual_assets.py --bootstrap-hf rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff --out-dir $env:SO101_ASSET_ROOT
# Option B: Verify an already-copied local bundle
.\.venv-cpu\Scripts\python.exe scripts\prepare_portable_dual_assets.py --verify-bundle $env:SO101_ASSET_ROOT
```

---

## 4. `laptop_8gb` Unified Profile Contract & First-Start OVRTX Note

Every stage (`view`, `expert`, `generate`, `evaluate`) shares one consistent `laptop_8gb` contract (`configs/data_factory_profiles/laptop_8gb.json`):
- `num_cert_envs=1`, `num_render_envs=1`, `cpu_workers=2`, `480×480` OVRTX (separated Stage 1 & Stage 2)
- `max_total_vram_mib=7168`, `max_idle_vram_mib=2048`
- `min_admission_ram_gib=12`, `hard_min_ram_gib=6`

> **OVRTX first-start shader compilation note:** On a cold shader cache, first-time OVRTX startup may spike host RAM — **`18–20 GiB` free host RAM is recommended** on the very first compile. Subsequent runs reuse the compiled shader cache comfortably within the `12 GiB` admission / `6 GiB` hard floor.
>
> **Protected `dwm.exe` identity fallback (non-elevated shells):** The WDDM guard verifies `dwm.exe` via its live image path or kernel `WTSEnumerateProcessesExW` virtual SID (`S-1-5-90-0-<SessionId>`) plus Authenticode and target-RTX-LUID non-compute counters (never by filename alone). If an unprivileged Windows shell returns `null` for `dwm.exe` `pUserSid`, re-run the live preflight/simulation from an **elevated PowerShell** (enables read-only `SeDebugPrivilege` for `QueryFullProcessImageNameW`) — no VRAM, RAM, or compute guard is weakened.

---

## 5. Scene Inspection, Expert Demo & Clean Generation

```powershell
$SIM_PY = "$PWD\.venv-sim\Scripts\python.exe"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

# Static 4-camera inspector (zero physics stepping, laptop_8gb caps propagated)
.\.venv-cpu\Scripts\python.exe scripts\factory.py view --task handover --profile laptop_8gb --view overview --seed 991100 --python $SIM_PY --out outputs\win_view_handover --check

# Run 1 guarded expert demo (N=1, 2 CPU workers, 7,168 MiB VRAM cap, 12/6 GiB RAM)
.\.venv-cpu\Scripts\python.exe scripts\factory.py expert --task handover --profile laptop_8gb --seed 985100 --python $SIM_PY --out outputs\win_handover_ep1 --check

# Generate 5 clean demos & verify LeRobot v3 export
.\.venv-cpu\Scripts\python.exe scripts\factory.py generate --task handover --profile laptop_8gb --count 5 --seed 985200 --render --python $SIM_PY --out outputs\win_handover_5 --check
.\.venv-cpu\Scripts\python.exe scripts\factory.py export --task handover --format verify --source-run outputs\win_handover_5 --check
```

Replace `--check` with `--execute --explicit-go` after reviewing the preflight JSON.

---

## 6. Verified Bounded 8 GB Training Probes (`c74a2c3`, PyAV, `Clean100`, `7,168 MiB` Cap Intact)

- **SmolVLA (`B8×2=16`, 50 updates, local snapshot):** **`PASS`** — `5,137 MiB` peak driver GPU (`PyTorch alloc/res N/M`), `13.25 GiB` min free host RAM, `65.99 s` (`1.16 steps/s` avg / `~2.1` steady-state), real EMA checkpoint saved. Offline `SmolVLMProcessor` (`num2words 0.5.14`): **`PASS`**.
  ```powershell
  # Pre-download pinned base snapshots once (train_smolvla.py auto-resolves local HF cache on Windows)
  .\.venv-train\Scripts\hf.exe download lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6
  .\.venv-train\Scripts\hf.exe download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad
  .\.venv-cpu\Scripts\python.exe scripts\factory.py train --task handover --model smolvla `
    --profile laptop_8gb --max-updates 50 --video-backend pyav `
    --lerobot-python .\.venv-train\Scripts\python.exe `
    --dataset outputs\win_handover_5\dataset\lerobot_v3_dataset --repo-id local/so101_clean100 `
    --out outputs\win_smolvla_probe --check
  ```
- **ACT Adaptive v2 (`B8×12=96`, 50 updates / 4,800 draws):** **`PASS`** — `3,624 MiB` PyTorch reserved, `4,558 MiB` peak driver GPU, `13.79 GiB` min free host RAM, `152.57 s` (`0.384 updates/s` during train), real EMA checkpoint saved.
  ```powershell
  $env:BACKBONE = "$PWD\assets\local\resnet18-f37072fd.pth"
  New-Item -ItemType Directory -Force -Path (Split-Path $env:BACKBONE) | Out-Null
  .\.venv-train\Scripts\python.exe -c "import hashlib, pathlib, shutil, torchvision.models as m; p=pathlib.Path(r'$env:BACKBONE'); m.resnet18(weights=m.ResNet18_Weights.IMAGENET1K_V1); src=next(pathlib.Path.home().glob('.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')); shutil.copy2(src, p); assert hashlib.sha256(p.read_bytes()).hexdigest()=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'; print('RESNET18_OK', p)"
  $SHA = (Get-FileHash outputs\win_handover_5\dataset\sha256_manifest.json -Algorithm SHA256).Hash.ToLower()
  .\.venv-cpu\Scripts\python.exe scripts\factory.py train --task handover --model act --data-profile fresh `
    --profile laptop_8gb --max-updates 50 `
    --python .\.venv-train\Scripts\python.exe `
    --dataset outputs\win_handover_5\dataset\lerobot_v3_dataset `
    --manifest outputs\win_handover_5\dataset\sha256_manifest.json --manifest-sha $SHA `
    --backbone $env:BACKBONE `
    --video-backend pyav --phys-batch 8 --eff-batch 96 --out outputs\win_act_probe --check
  ```
- **Diffusion H32 (`293.1M` params):** **`HOLD` on `laptop_8gb`** (`5.86 GB` decimal / `5.46 GiB` binary static FP32/Adam/EMA before activations — CLI fails closed with `--profile laptop_8gb`; run on `12–16 GB+`).
- **Cosmos3-Edge R32 (`19.72 GiB` PyTorch) & X-VLA (`21.63 GiB` PyTorch / `25.1 GiB` total):** require `24–32 GB` workstation or cloud A100/G4.

---

## 7. `N=1` Sequential Evaluation & Native Windows Eval Studio Smoke Check

```powershell
$SIM_PY = "$PWD\.venv-sim\Scripts\python.exe"
# N=1 sequential evaluation matching outputs\win_act_probe (run dir auto-resolves latest EMA checkpoint)
.\.venv-cpu\Scripts\python.exe scripts\factory.py evaluate --task handover --model act --split dev4 --profile laptop_8gb `
  --checkpoint outputs\win_act_probe `
  --lerobot-python .\.venv-train\Scripts\python.exe `
  --python $SIM_PY --record-videos failed --out outputs\win_eval --check

# Native Windows Eval Studio v3.1 smoke check (read-only, zero Node.js)
$env:PYTHONPATH="src"; .\.venv-cpu\Scripts\python.exe scripts\factory.py studio --host 127.0.0.1 --port 8420
```

---

## 8. RTX 4070 8 GB Requalification Checklist

1. [ ] `git pull` latest `main` and confirm `assets/hex_prism.usda` has zero `\r\n` and matches SHA-256 `3487c8d3...` (`scripts\check_env.py`).
2. [ ] Confirm `LongPathsEnabled=1` and NVIDIA driver `R580 >= 582.41` or `R595 >= 595.97`.
3. [ ] Install `.venv-cpu`, `.venv-sim` (`cu130`), and `.venv-train` (`cu132`) with `uv --no-config` and pass `torch.ones(2, device='cuda') * 2` in both GPU venvs.
4. [ ] Run full CPU `pytest` suite (expect unprivileged symlink tests skipped cleanly; zero security/profile failures).
5. [ ] Launch Eval Studio natively (`http://127.0.0.1:8420`) and confirm all preloaded `locked40` runs + video previews render.
6. [ ] Copy local `portable_dual_assets`, set `$env:SO101_ASSET_ROOT`, verify all 21 bundle dependencies against the producer-pinned digest via `scripts\prepare_portable_dual_assets.py --verify-bundle $env:SO101_ASSET_ROOT`, and pass `factory.py view --profile laptop_8gb --check` → `--execute --explicit-go` (noting cold OVRTX shader-cache RAM).
7. [ ] Run `factory.py expert` & `factory.py generate --profile laptop_8gb --count 5 --render` + `export --format verify`.
8. [ ] Qualify 8 GB training (`SmolVLA B8×2`/`B4×4` & `ACT B8×12`) and `factory.py evaluate --profile laptop_8gb --record-videos failed`.

[← Back to README](../README.md) · [Hardware & VRAM Audit](HARDWARE_AND_PERFORMANCE.md)
