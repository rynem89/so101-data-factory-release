# SO-101 Data Factory

Generate physics-verified demonstrations for **two SO-101 robot arms** across **four implemented bimanual tasks with distinct qualification status** — **no teleoperation required**.

**Stack:** [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [Isaac Lab 3.1](https://github.com/isaac-sim/IsaacLab) · [Newton 1.9](https://github.com/newton-physics/newton) · [LeRobot v0.7.1](https://github.com/huggingface/lerobot) · **Deep-Dives:** [Environment & 480×480 Cameras](docs/ENVIRONMENT.md) · [SO-101 Calibration](docs/SO101_HARDWARE_AND_SIM_CALIBRATION.md) · [Assets & Licenses](docs/ASSETS_AND_LICENSES.md)

> **Simulation only.** Original code, configs, and docs are [Apache 2.0](LICENSE) ([review status](REVIEW_STATUS.md)). **Versioning:** Python package version in `pyproject.toml` is `2.0.0` (4-task v2 API schema); public GitHub Release tags follow `v1.0.0` / `v1.0.1`. Ubuntu Linux (`RTX 5090 32 GiB`, `64 GB` RAM) is the verified reference baseline. **Native Windows 11 (`RTX 4070 8 GB`): CPU tools, Eval Studio, Stage 1 handover physics (`5,185 MiB`), and bounded 8 GB ACT/SmolVLA training verified; Stage 2 full 3-camera rendering experimental (not yet qualified on 32 GB RAM).**

---

## Try It Now (< 2 Minutes)

Pick your track — you do **not** need a GPU, Isaac Sim, or external USD assets to inspect results, data schemas, and Eval Studio.

### Track A — CPU-Only (Zero GPU, Zero External Assets)
```bash
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory && cd so101-data-factory
uv venv --python 3.12 .venv-cpu && uv --no-config pip install --python .venv-cpu/bin/python -e ".[dev]"
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
.venv-cpu/bin/python scripts/check_env.py
.venv-cpu/bin/python scripts/factory.py studio --host 127.0.0.1 --port 8420
```
Open **`http://127.0.0.1:8420`** to browse all **16** preloaded `locked40` benchmark records (**13 of 16** with full 40-seed outcome chips; **6 of 16** champion/base records with exact per-checkpoint recipe cards, 10 historical checkpoints marked unavailable with zero fallback inheritance) and verified passing rollout GIFs.

### Track B — Native Simulation (Generate Data or Evaluate)
- **Ubuntu Linux (Verified — RTX 5090 32 GiB):** see the self-contained **[Ubuntu End-to-End `handover` Walkthrough](docs/QUICKSTART.md#self-contained-handover-walkthrough-ubuntu-linux)**.
- **Native Windows 11 (`RTX 4070 8 GB`):** CPU tools, Eval Studio, Stage 1 handover physics (`5,185 MiB`), and bounded 8 GB ACT/SmolVLA training verified; Stage 2 full 3-camera rendering experimental (not yet qualified on 32 GB RAM) — see **[Windows 11 PowerShell Walkthrough](docs/QUICKSTART.md#self-contained-handover-walkthrough-windows-11-powershell)** and **[Windows 11 Laptop Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md)**.
- **External robot bundle (`portable_dual_assets`, `75.41 MiB`, 21 deps):** Excluded from Git to stay under `< 1 MiB`/file — the 19 RobotStudio Standard/SysID USD inputs are **Apache 2.0** (with `17` `OmniPBR` prim references and **zero `.mdl` shader bytes**). Verify an existing bundle with `scripts/prepare_portable_dual_assets.py --verify-bundle "$SO101_ASSET_ROOT"` or opt-in `--bootstrap-hf rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff --out-dir "$SO101_ASSET_ROOT"` (see [Assets & Licenses](docs/ASSETS_AND_LICENSES.md)).

### Track C — Training-Only (Local GPU or Cloud, No Isaac Sim Required)
```bash
uv venv --python 3.12 .venv-train
uv --no-config pip install --python .venv-train/bin/python -r configs/requirements-lerobot.txt "peft>=0.14.0" -e .
# All 8 SO-101 HF repos are public and ungated (no login needed; use .venv-train/bin/hf auth login only for gated upstream base models).
.venv-train/bin/hf download rynem8/so101-newton-clean100-causal12 --repo-type dataset --revision 6bae37894048da30b177a68b61eb9721a7e7a59a --local-dir datasets/clean100-causal12
```

### Skip Generation & Training: Download a Checkpoint & Evaluate Directly
```bash
# Example: download verified Diffusion 28K EMA (public & ungated, no HF login needed) and run handover evaluation
export CPU_PY="$PWD/.venv-cpu/bin/python"
export SIM_PY="$PWD/.venv-sim/bin/python"
export TRAIN_PY="$PWD/.venv-train/bin/python"
export SO101_ASSET_ROOT="$PWD/assets/local/portable_dual_assets"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
.venv-train/bin/hf download rynem8/so101-newton-diffusion-clean100-ema --revision 8a390a162713dbf36a454667e4373f2839cd2646 --local-dir checkpoints/diffusion_28k
unset CUDA_VISIBLE_DEVICES
"$CPU_PY" scripts/factory.py evaluate --task handover --model diffusion --split dev4 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --asset-root "$SO101_ASSET_ROOT" \
  --checkpoint checkpoints/diffusion_28k --record-videos failed --out outputs/eval_diff_dev4 --check
# Replace --check with --execute --explicit-go to run on GPU, then inspect in Eval Studio:
"$CPU_PY" scripts/factory.py studio --runs-dir outputs/eval_diff_dev4 --videos-dir outputs/eval_diff_dev4/videos
```

---

## Four Implemented Bimanual Tasks (Distinct Qualification Status)

Click any task name to open its deep-dive (scene script, layout, parameters, Python modules, exact prompt, and known limits).

| [`handover` — Cube Handover (Flagship)](docs/TASKS_AND_DEMO_WORKFLOW.md#handover) | [`stack` — Concurrent 3-Cube Stack](docs/TASKS_AND_DEMO_WORKFLOW.md#stack) |
|---|---|
| ![Handover perspective](assets/media/handover/perspective.png) | ![Stack perspective](assets/media/stack/perspective.png) |
| ![Handover 3 camera views](assets/media/handover/cameras_3view.png) | ![Stack 3 camera views](assets/media/stack/cameras_3view.png) |
| ![Handover 3-camera demo](assets/media/handover/demo.gif) | ![Stack 3-camera demo](assets/media/stack/demo.gif) |
| Left picks red cube → mid-air handover → right places in basket → both home. Supports clean & optional handover-only corrective cohorts. | Concurrent 3-cube tower (Blue, Red, Green) with measured-boundary replanning and safe dual-arm retreat. |

| [`sorting` — Same-Color Cube Sorting](docs/TASKS_AND_DEMO_WORKFLOW.md#sorting) | [`box` — Loaded Handled-Box Transfer](docs/TASKS_AND_DEMO_WORKFLOW.md#box) |
|---|---|
| ![Sorting perspective](assets/media/sorting/perspective.png) | ![Box perspective](assets/media/box/perspective.png) |
| ![Sorting 3 camera views](assets/media/sorting/cameras_3view.png) | ![Box 3 camera views](assets/media/box/cameras_3view.png) |
| ![Sorting 3-camera demo](assets/media/sorting/demo.gif) | ![Box 3-camera demo](assets/media/box/demo.gif) |
| Direct Red/Blue placement plus table-supported Green relay with dynamic retention and clearance checks. | Dual-arm lift of an open box holding 20 loose hex nuts onto a shelf without spilling, staged release, retreat. |

---

## Task-by-Stage & Platform Support Matrices

### Task-by-Stage Support Matrix

| Task | `view` | `expert` | `generate` | `export` (LeRobot v3) | `train` (`fresh`) | `evaluate` (built-in) | `studio` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`handover`** *(verified end-to-end)* | Yes | Yes | Clean + corrective | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | **Yes** (`act`/`diffusion`/`cosmos`; SmolVLA/X-VLA via standalone evaluators) | **Yes** |
| **`stack`** | Yes | Yes | Clean* (`5/10` accepted & exported, `6,651` frames) | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | Wire task evaluator* | Via custom receipt |
| **`sorting`** | Yes | Yes | Clean* (`6/10` Stage-1 certified & exported, `11,863` frames) | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | Wire task evaluator* | Via custom receipt |
| **`box`** *(needs `SO101_BOX_SOURCE`)* | Yes | Yes | Clean* (`6/10` accepted & exported, `5,058` frames) | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | Wire task evaluator* | Via custom receipt |

*\*Data generation and LeRobot v3 export are verified across all 4 tasks (`handover` reference, `stack` `5/10`, `sorting` `6/10`, `box` `6/10`). Closed-loop learned-policy benchmarks and built-in `factory.py evaluate` currently target `handover` (`cube_handover_v1`) **only** — no trained-policy results exist for `stack`, `sorting`, or `box`. See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md#evaluating-stack-sorting-box-or-custom-tasks-closed-loop) to wire `stack`, `sorting`, `box`, or custom evaluators.*

### Hardware Compatibility Matrix

Full measured VRAM/RAM/wall audit, `OVRTX` host-RAM findings, and Stage-2 retry commands: **[Hardware & VRAM Audit](docs/HARDWARE_AND_PERFORMANCE.md)**.

| Workload / Platform | GPU VRAM | Host RAM | Status | Scope |
|---|---|---|---|---|
| **CPU tools, docs & Eval Studio** | None required | `16 GB` suggested *(verified on `32 GB`)* | **Verified** | Planning, verification, read-only Eval Studio v3.1 |
| **Native Windows 11 (`RTX 4070 8 GB`)** | **`8 GB`** *(Stage 1 `5,185 MiB`; ACT `4,558 MiB`; SmolVLA `5,137 MiB`)* | **`32 GB`** *(render rec. `48 GB`, pref. `64 GB`)* | **Partially verified** | CPU tools, Eval Studio, Stage 1 handover physics (`5,185 MiB`), and bounded 8 GB ACT/SmolVLA training verified; Stage 2 full 3-camera rendering experimental (not yet qualified on 32 GB RAM) |
| **Ubuntu Linux — full pipeline (smaller tier)** | `12–16 GB` starting rec. | `32 GB` starting rec. | **Lower tier unverified** | Not yet independently measured on `32 GB` Ubuntu |
| **Ubuntu Linux — reference workstation** | **`32 GiB`** *(RTX 5090)* | **`64 GB`** | **Verified reference** | Full Stage 0/1/2, export, all 5 models, `N=16` `locked40` eval |
| **Policy training** | Model/recipe-dependent | Recipe-dependent | **CUDA-compatible** | RTX 50-series not required; see [per-model table](docs/HARDWARE_AND_PERFORMANCE.md#3-per-model-measured-requirements-table-clean100-locked40-sim-only) |
| **WSL2** | CUDA-only | — | **Partial** | Local `OVRTX` camera rendering is **not supported** |

Implemented `--profile` flags in `configs/data_factory_profiles/` are **`laptop_8gb`**, **`canonical_n1`**, and **`canonical_n16_32g`**. The `12 / 16 / 24 GB` rows below are **hardware-tier recommendations** (not separate `--profile` names).

| GPU VRAM Tier | Implemented `--profile` / Tier Label | Stage 2 Rendering (`480×480`) | Training (`ACT` / `SmolVLA` / `Diffusion` / `X-VLA` / `Cosmos`) |
|---|---|---|---|
| **8 GB** *(RTX 4070)* | `--profile laptop_8gb` *(Experimental for full render)* | Stage-1 physics **Verified**; Stage 2 render **Experimental** | **Bounded 50-update probes Verified:** ACT `B8×12` (`4,558 MiB` peak), SmolVLA `B8×2` (`5,137 MiB` peak); **Diffusion `HOLD`** (`5.86 GB` / `5.46 GiB` static) |
| **12–16 GB** | *Hardware-tier recommendation* (`--profile canonical_n1` or custom flags) | *Lower tier unverified* | *Candidate:* ACT / SmolVLA / Diffusion `B16×4`; Cosmos/X-VLA out of scope |
| **24 GB** *(3090 / 4090)* | *Hardware-tier recommendation* (`--profile canonical_n1` or custom flags) | *Lower tier unverified* | *Candidate:* ACT / SmolVLA / Diffusion; Cosmos `B2×4` / X-VLA `B2×8` tight |
| **32 GiB** *(RTX 5090)* | `--profile canonical_n16_32g` (`N=16`) | **Verified** | **Verified** (all 5 supported models, full `Clean100` `locked40`) |

---

## Linear 7-Step Workflow (`view → expert → generate → export → train → evaluate → studio`)

`scripts/factory.py` prints a dry-run JSON plan by default. Add **`--check`** for CPU preflight, or **`--execute --explicit-go`** to run the guarded native command. For full copy-paste variable definitions on Linux and Windows 11, open **[Quickstart](docs/QUICKSTART.md)**.

### Step 1 — Inspect Environment (`factory.py view`)
Open the static scene inspector (no physics stepping) and switch between `perspective`, `overview`, `left_wrist`, and `right_wrist`.
→ Deep-dives: **[GUI Preview](docs/GUI_PREVIEW.md)** · **[480×480 Camera Rig](docs/ENVIRONMENT.md#calibrated-3-camera-rig-480--480--20-hz-synchronized)**

```bash
python scripts/factory.py view --task handover --view overview --seed 991100 --out outputs/view_handover --check
```

### Step 2 — Run 1 Expert Demo (`factory.py expert`)
Plan, physically certify under 60 Hz guards, and render **1 demo** at any chosen or `random` seed (replace `--task handover` with `stack`, `sorting`, or `box` to test the other tasks).
→ Deep-dives: **[How the Expert Works](docs/EXPERT_AND_SCHEDULEGEN.md)** · **[Build Your Own Task](docs/BUILD_YOUR_OWN.md)**

```bash
python scripts/factory.py expert --task handover --seed 985100 --out outputs/handover_ep1 --check
```

### Step 3 — Multiply Clean Demos with ScheduleGen (`factory.py generate`)
Adapt expert motion across randomized seeds headless (`--gui` is single-demo handover only). **Use clean demos (`--category normal`) by default for training all 4 tasks.**
→ Deep-dives: **[ScheduleGen Internals](docs/EXPERT_AND_SCHEDULEGEN.md#schedulegen-multiplying-clean-demos-across-seeds)** · **[Corrective Demos (handover-only)](docs/CORRECTIVE_DEMONSTRATIONS.md)**

![ScheduleGen 4-Stage Pipeline](assets/media/arch/schedulegen_pipeline.svg)

```bash
python scripts/factory.py generate --task handover --count 10 --workers 4 --seed 985200 --render --out outputs/handover_10 --check
```

### Step 4 — Export to LeRobot v3 (`factory.py export`)
Convert accepted trajectories into **[LeRobot v3](https://huggingface.co/docs/lerobot/)** (`--render` in Step 3 runs this automatically).
→ Deep-dives: **[Data & Clean100 Schema](docs/DATA_AND_CLEAN100.md)** · **[Quality Report](docs/FACTORY_QUALITY_REPORT.md)**

```bash
python scripts/factory.py export --task handover --format verify --source-run outputs/handover_10 --check
```

**Data & Prompt Contract:**

| Field / File | Format | ACT / Diffusion | SmolVLA / Cosmos3-Edge / X-VLA |
|---|---|---|---|
| **3 MP4 streams** | `videos/observation.images.{overview,left_wrist,right_wrist}/chunk-000/*.mp4` (`480×480 @ 20 Hz`) | Yes | Yes *(SmolVLA renames to `camera1/2/3`)* |
| **`observation.state`** | `data/chunk-000/file-000.parquet` (`12D` measured rad: left 6, right 6) | Yes | Yes |
| **`action`** | `data/chunk-000/file-000.parquet` (`12D` absolute joint-target rad) | Yes | Yes |
| **Task prompt** | `meta/tasks.parquet` (`task` string column) | Ignored (single-task) | **Required** (must match training prompt) |

Exact prompts written to `meta/tasks.parquet`:
- **`handover`:** `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."`
- **`stack`:** `"Concurrently place the blue base cube with the right arm while the left arm grasps and pre-stages the red cube, stack the red cube onto the measured blue base while the right arm concurrently acquires the green cube (via direct pick or cross-side handover), then stack the green cube onto the measured 2-cube tower and retreat both arms home."`
- **`sorting`:** `"Match colors: Red->Center, Blue->Right, Green->Left"` *(dynamic via `format_multicolor_sort_prompt(color_to_bin)`)*
- **`box`:** `"Both arms lift the open handled box together, move it straight forward onto the centered green shelf without spilling any contents, release and return home."`

### Step 5 — Train Policies (`factory.py train`)
**5 Supported Models:** **Cosmos3-Edge R32**, **Diffusion H32**, **SmolVLA**, **X-VLA**, and **ACT Adaptive v2**. All train via `lerobot==0.7.1` on the exact same LeRobot v3 export (see **[Training Recipes Hub](docs/TRAINING_RECIPES.md)** for full commands & hardware scaling).

> **Experimental / Unsupported Data Contracts:** **GR00T N1.7** and **π0.5** have CPU-only dataset converter contracts in [VLA/WAM Adapters](docs/VLA_WAM_ADAPTERS.md) — no bundled trainers or verified benchmark results.

```bash
# Ubuntu RTX 5090 — Cosmos3-Edge R32 LoRA (replace --check with --execute --explicit-go for GPU)
export TRAIN_PY="${TRAIN_PY:-$PWD/.venv-train/bin/python}"
export DATA="${DATA:-$PWD/outputs/handover_10/dataset/lerobot_v3_dataset}"
export MANIFEST="${MANIFEST:-$PWD/outputs/handover_10/dataset/sha256_manifest.json}"
export SHA="${SHA:-$(sha256sum "$MANIFEST" | cut -d' ' -f1)}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
python scripts/factory.py train --task handover --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache "$HF_HUB_CACHE" --updates 1000 --save-every-applied 500 \
  --cpu-receipt outputs/cosmos_cpu.json --out outputs/cosmos_handover --check

# Native Windows 11 RTX 4070 8 GB — guarded SmolVLA probe (B8x2, eff=16, PyAV fallback)
.\.venv-cpu\Scripts\python.exe scripts\factory.py train --task handover --model smolvla `
  --profile laptop_8gb --max-updates 50 --video-backend pyav `
  --lerobot-python .\.venv-train\Scripts\python.exe `
  --dataset outputs\handover_5\dataset\lerobot_v3_dataset --repo-id local/so101-handover `
  --out outputs\win_smolvla_probe --check
```

### Step 6 — Evaluate (`factory.py evaluate`) & Verified Simulation Benchmarks
Evaluate closed-loop on `dev4`, `dev8`, or **`locked40`** (`20` nominal `5000..5019` + `20` randomized `5100..5119`).
→ Deep-dives: **[Evaluation & Results](docs/EVALUATION_AND_RESULTS.md)** · **[Reproducibility](docs/REPRODUCIBILITY.md)**

**Metric Definitions (Simulation Only — Zero Physical-Robot Claims):**
- **Task Completion — `RW1650` Basket (Primary, `82.5 s` / `1,650` ticks):** Full pickup, lift, mid-air handover, and settled cube inside the basket (≥0.5 s). Logs in-jaw slip without failing solely for slip; **all hard safety guards remain active** (`3.35 Nm` torque, forbidden/distractor contacts, wrist camera clearance, drop).
- **`RW1650+retreat` (Retreat-Inclusive):** Same basket completion **plus** 3 s simultaneous resting cube and both arms within 3° of home.
- **`Strict1050` (`52.5 s` / `1,050` ticks):** Same full task + 3 s resting-at-home dwell; in-jaw slip `>5 mm` or `>10°` under sole support fails strict.
- **Latency:** Policy-only inference measured on RTX 5090 at `H=8` (`400 ms` chunk budget at `20 Hz`). Zero simulator FPS benchmarks published.

| Supported Policy (Frozen EMA) | Task Completion: `RW1650` Basket (Nom / Rnd) | `RW1650+retreat` (Retreat-Inclusive) | `Strict1050` (Nom / Rnd) | Training Exposure | Policy Latency (cohort-labeled, vs `400 ms`) |
|---|---:|---:|---:|---:|---:|
| **[Cosmos3-Edge R32 `36K` EMA](docs/recipes/cosmos3_edge.md)** | **36/40 (90.0%)** (`16 nom / 20 rnd`) | 34/40 (85.0%) | **32/40 (80.0%)** (`16/16`) | **`~288K` draws (`3.79×`)** | `615.94 / 648.50 ms` `4-seed preview` mean/p95 (`1.54× / 1.62×` > `400 ms`) |
| **[Diffusion 28K EMA](docs/recipes/diffusion.md)** | **28/40 (70.0%)** (`17/11`) | 28/40 (70.0%) | **28/40 (70.0%)** (`17/11`) | `1.792M` draws (`21.9×`) | `56.51 / 63.60 ms` `4-seed preview` mean/p95 (`0.14×` ≤ `400 ms`) |
| **[SmolVLA 32K EMA](docs/recipes/smolvla.md)** | **26/40 (65.0%)** (`16/10`) | 26/40 (65.0%) | **25/40 (62.5%)** (`16/9`) | `512K` draws (`6.20×`) | `89.89 ms` `locked40` mean (`0.22×`); `94.28 / 98.52 ms` `4-seed preview` mean/p95 |
| **[X-VLA v5 12K PowerEMA](docs/recipes/xvla.md)** | **24/40 (60.0%)** (`11/13`) | 24/40 (60.0%) | **24/40 (60.0%)** (`11/13`) | **`192K` draws (`2.33×`)** | `57.78 ms` `locked40` mean (`0.14×`); `62.68 / 65.07 ms` `4-seed preview` mean/p95 |
| **[ACT Adaptive v2 EMA](docs/recipes/act.md)** | **20/40 (50.0%)** (`8/12`) | 20/40 (50.0%) | **18/40 (45.0%)** (`7/11`) | `1.792M` draws (`22.5×`) | `21.50 / 22.03 ms` `4-seed preview` mean/p95 (`0.05×` ≤ `400 ms`) |

*Training exposure and checkpoint selection differ across policies. See [Hardware & VRAM Audit](docs/HARDWARE_AND_PERFORMANCE.md) for measured PyTorch vs total GPU VRAM and [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md) for smoothness/jerk telemetry.*

### Step 7 — Inspect & Compare in Eval Studio v3.1 (`factory.py studio`)
Zero-Node.js, strictly read-only web dashboard shipping with **16** verified `locked40` records (**13 of 16** with full 40-seed outcome chips; **6 of 16** champion/base records with exact per-checkpoint recipe cards, historical checkpoints marked unavailable).
→ Deep-dive: **[Eval Studio v3.1 Guide](docs/EVAL_STUDIO.md)**

```bash
python scripts/factory.py studio --host 127.0.0.1 --port 8420
```

### Verified Passing Closed-Loop Eval Previews (`locked40`, `Strict` + `RW+retreat`)

| Cosmos3-Edge R32 `36K` (Nominal `5001`) | Cosmos3-Edge R32 `36K` (Random `5100`) | Diffusion H32 (Nominal `5001`) |
|---|---|---|
| ![Cosmos 36K seed 5001 pass](assets/media/eval/cosmos36k_seed5001_nom.gif) | ![Cosmos 36K seed 5100 pass](assets/media/eval/cosmos36k_seed5100_rand.gif) | ![Diffusion seed 5001 pass](assets/media/eval/diffusion_seed5001_nom.gif) |

| Diffusion H32 (Random `5100`) | ACT Adaptive v2 (Random `5100`) | ACT Adaptive v2 (Random `5101`) |
|---|---|---|
| ![Diffusion seed 5100 pass](assets/media/eval/diffusion_seed5100_rand.gif) | ![ACT seed 5100 pass](assets/media/eval/act_seed5100_rand.gif) | ![ACT seed 5101 pass](assets/media/eval/act_seed5101_rand.gif) |

| SmolVLA 32K EMA (Nominal `5002`) | SmolVLA 32K EMA (Random `5101`) | X-VLA v5 12K EMA (Nominal `5002`) | X-VLA v5 12K EMA (Random `5105`) |
|---|---|---|---|
| ![SmolVLA seed 5002 pass](assets/media/eval/smolvla_seed5002_nom.gif) | ![SmolVLA seed 5101 pass](assets/media/eval/smolvla_seed5101_rand.gif) | ![X-VLA seed 5002 pass](assets/media/eval/xvla_seed5002_nom.gif) | ![X-VLA seed 5105 pass](assets/media/eval/xvla_seed5105_rand.gif) |

---

## Hosted on Hugging Face (Public & Ungated — No Token Required)

| Artifact | Hugging Face Repo | Local Guide / Card |
|---|---|---|
| **Clean100 Dataset** (100 normal handover demos, causal12, `6bae37894048`) | [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) | [Dataset Card](docs/hf_cards/DATASET_CARD_clean100.md) |
| **Corrective80 Dataset** (80 scripted recovery demos, separate, `afa009217e98`) | [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) | [Corrective Docs & GIFs](docs/CORRECTIVE_DEMONSTRATIONS.md) |
| **Assets Pack** (`portable_dual_assets` 75.41 MiB + `box` source 52.48 MiB, `1fb06e073937`) | [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) | [Assets & Licenses](docs/ASSETS_AND_LICENSES.md) |
| **Cosmos3-Edge R32 `36K` EMA** (LoRA adapter, `1740283f4fbf`; base downloaded separately) | [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) | [Cosmos Recipe](docs/recipes/cosmos3_edge.md) |
| **Diffusion H32 EMA** (28K frozen EMA weights, `8a390a162713`) | [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) | [Model Card](docs/hf_cards/MODEL_CARD_diffusion_28k_ema.md) |
| **SmolVLA 32K EMA** (32K frozen PowerEMA weights, `f8f0f0aeffed`) | [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) | [SmolVLA Recipe](docs/recipes/smolvla.md) |
| **X-VLA v5 12K PowerEMA** (12K frozen PowerEMA weights, `0dee555a42b4`, 2 passing videos) | [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) | [X-VLA Recipe](docs/recipes/xvla.md) |
| **ACT Adaptive v2 EMA** (1.792M frozen EMA weights, `5e8cebc8ce7e`) | [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) | [Model Card](docs/hf_cards/MODEL_CARD_act_adaptive_1792k_ema.md) |

[Full documentation index](docs/README.md) · [Factory CLI](docs/FACTORY_CLI.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
