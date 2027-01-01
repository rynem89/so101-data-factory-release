# SO-101 Data Factory

Generate physics-verified demonstrations for **two SO-101 robot arms** across **four rigid bimanual manipulation tasks** — **no teleoperation required**.

**Stack:** [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [Isaac Lab 3.1](https://github.com/isaac-sim/IsaacLab) · [Newton 1.9](https://github.com/newton-physics/newton) · [LeRobot v0.7.1](https://github.com/huggingface/lerobot) · **Local Deep-Dives:** [Environment & 480×480 Cameras](docs/ENVIRONMENT.md) · [SO-101 Calibration & Motors](docs/SO101_HARDWARE_AND_SIM_CALIBRATION.md)

> **Simulation only.** CPU planning, inspection, and verification run on Linux (Python 3.12, no GPU required). Full physics, rendering, and policy training require an NVIDIA GPU with licensed local SO-101 USD assets (reference runs use an RTX 5090, 32 GB VRAM). Original source, configs, and docs are [Apache 2.0](LICENSE) ([assets & licenses](docs/ASSETS_AND_LICENSES.md), [review status](REVIEW_STATUS.md)).

---

## Four Rigid Bimanual Tasks

Click any task name to open its deep-dive (scene script, initial layout, configurable parameters, Python modules, exact prompt, and known limits).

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

## Prerequisite: Licensed External Robot USD Assets

NVIDIA-derived SO-101 USD binaries are **not** bundled in this repository. Before running live simulation (`view`, `expert`, `generate`, `evaluate`), supply your locally prepared dual-asset bundle via `SO101_ASSET_ROOT` (or `--asset-root`) — see **[Assets & Licenses](docs/ASSETS_AND_LICENSES.md#3-stage-robot-usd-derivation-chain-not-fully-self-contained)** and `scripts/prepare_robot_assets.py`. CPU planning, schema checks, and Eval Studio run without them.

---

## 3-Step Install (CPU First)

Requires Python 3.12, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` / `ffprobe`. Keep `.venv-sim` and `.venv-train` separate because their PyTorch versions differ. See [Quickstart](docs/QUICKSTART.md), [Environment](docs/ENVIRONMENT.md), and [Hardware & VRAM Audit](docs/HARDWARE_AND_PERFORMANCE.md).

### Ubuntu Linux (Verified — Reference RTX 5090 32 GB)

```bash
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory && cd so101-data-factory
uv venv --python 3.12 .venv-cpu && source .venv-cpu/bin/activate && uv pip install -e .
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" && python scripts/so101_factory.py doctor && python scripts/factory.py list
```

### Windows 11 Native (Partially Tested — Stack/CUDA/Studio Verified; Sim & 8 GB Training Qualification In Progress)

PowerShell native setup — full walkthrough & 8-step requalification checklist in **[Windows 11 Laptop Qualification Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md)** (check NVIDIA driver `R580 >= 582.41` or `R595 >= 595.97` for KB5074109 Vulkan stability and Windows Long Paths). Always pass `--no-config` to `uv` so `.venv-sim` (`cu130`, `torch==2.11.0`) and `.venv-train` (`cu132`, `torch==2.15.0`) stay completely isolated:

```powershell
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory; cd so101-data-factory
uv venv --python 3.12 .venv-cpu; uv --no-config pip install --python .\.venv-cpu\Scripts\python.exe -e ".[dev]"
$env:PYTHONPATH="$PWD\src"; $env:CUDA_VISIBLE_DEVICES=""; .\.venv-cpu\Scripts\python.exe scripts\check_env.py; .\.venv-cpu\Scripts\python.exe scripts\factory.py list
# Native Eval Studio smoke check (read-only, zero Node.js):
.\.venv-cpu\Scripts\python.exe scripts\factory.py studio --host 127.0.0.1 --port 8420
```

```powershell
# Isolated Sim (.venv-sim, cu130 / torch==2.11.0) & Train (.venv-train, cu132 / torch==2.15.0)
uv venv --python 3.12 .venv-sim
uv --no-config pip install --python .\.venv-sim\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 -r configs\requirements-sim.txt -e .
uv venv --python 3.12 .venv-train
uv --no-config pip install --python .\.venv-train\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu132 -r configs\requirements-lerobot.txt "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" -e .
# Verify real CUDA compute (clear CPU-only env var first):
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
.\.venv-train\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.ones(2, device='cuda') * 2)"
```

---

## Task-by-Stage & Platform Support Matrices

### Task-by-Stage Support Matrix

| Task | `view` | `expert` | `generate` | `export` (LeRobot v3) | `train` (`fresh`) | `evaluate` (built-in) | `studio` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`handover`** *(flagship)* | Yes | Yes | Clean + corrective | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | **Yes** (`dev4`/`dev8`/`locked40`) | **Yes** |
| **`stack`** | Yes | Yes | Clean* (`CPU fixed; 10-demo live GPU rerun pending`) | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | Wire task evaluator* | Via custom receipt |
| **`sorting`** | Yes | Yes | Clean* (`CPU fixed; 10-demo live GPU rerun pending`) | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | Wire task evaluator* | Via custom receipt |
| **`box`** | Yes | Yes | Clean* (`FK fixed; 10-demo live GPU rerun pending`) | Yes | CLI: ACT/SmolVLA/Diff/Cosmos · Recipe: X-VLA | Wire task evaluator* | Via custom receipt |

*\*Built-in learned-policy closed-loop evaluation currently targets `handover` (`cube_handover_v1`). See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md#evaluating-stack-sorting-box-or-custom-tasks-closed-loop) to wire `stack`, `sorting`, `box`, or custom evaluators.*

### Platform & Hardware Tier Matrix

| Platform | Status | Scope |
|---|---|---|
| **Ubuntu Linux** | **Verified** (`RTX 5090 32 GB`) | Full Stage 0/1/2 generation, LeRobot v3 export, training, `locked40` eval, Eval Studio |
| **Native Windows 11** | **HOLD — awaiting post-P0 laptop retest** (`RTX 4070 8 GB`) | Stack, CUDA (`cu130`/`cu132`), and Eval Studio verified; P0 WDDM guard, watchdog FD, Diffusion pointer, and asset verifier fixes ready for laptop retest |
| **WSL2** | **CUDA-only** | Local `OVRTX` camera rendering is **not supported** under WSL2 |

| GPU VRAM Tier | Profile | Generation (`480×480` OVRTX) | Training (`ACT` / `SmolVLA` / `Diffusion` / `Cosmos` / `X-VLA`) | Evaluation (`evaluate`) |
|---|---|---|---|---|
| **8 GB** *(RTX 4070 Laptop)* | `laptop_8gb` (`N=1`, `7,168 MiB`, `12/6 GiB` RAM) | *HOLD — awaiting post-P0 laptop retest* | ACT `B8×12` & SmolVLA `B8×2` (`--max-updates`); **Diffusion `HOLD`** (`~5.86 GiB` static) | `N=1` sequential *Candidate* |
| **12–16 GB** | `canonical_n1` | *Candidate* | ACT / SmolVLA / Diffusion `B16×4` *Candidate* | `N=1` *Candidate* |
| **24 GB** *(RTX 3090 / 4090)* | `canonical_n1` → `N=4–8` | *Candidate* | ACT / SmolVLA / Diffusion *Candidate*; Cosmos/X-VLA tight | `N=1–8` *Candidate* |
| **32 GB** *(RTX 5090)* | `canonical_n16_32g` (`N=16`) | **Verified** | **Verified** (all 5 policies) | **Verified** (`N=16` `locked40`) |
| **Cloud A100 40–80 GB / G4** | Train-only | Check OVRTX driver | *Candidate* (all 5 policies) | Check OVRTX driver |

---

## Linear 6-Step Workflow

`scripts/factory.py` prints a dry-run JSON plan by default. Add `--check` for CPU preflight, or `--execute --explicit-go` to run the guarded native command. Set `SO101_ASSET_ROOT` (or pass `--asset-root`) for local licensed dual robot assets.

### Step 1 — Inspect Environment (`factory.py view`)
Open the static scene inspector (no physics stepping) and switch between `perspective`, `overview`, `left_wrist`, and `right_wrist`.
→ Deep-dive: **[GUI Preview & Camera Inspector](docs/GUI_PREVIEW.md)** · **[480×480 Camera Rig](docs/ENVIRONMENT.md#calibrated-3-camera-rig-480--480--20-hz-synchronized)**

```bash
python scripts/factory.py view --task handover --view overview --seed 991100 --out outputs/view_handover --check
```

### Step 2 — Run 1 Expert Demo (`factory.py expert`)
Plan, physically certify under 60 Hz guards, and render **1 demo** at any chosen or `random` seed. Writes `stage1_cert/` (certified 20 Hz trajectory + rejection ledger) and synchronized 3-camera MP4 videos under `dataset/` (or `export/` for `box`).
→ Deep-dive: **[How the Expert Works (Modules & Libraries)](docs/EXPERT_AND_SCHEDULEGEN.md)** · **[Build Your Own Expert & Task](docs/BUILD_YOUR_OWN.md)**

```bash
python scripts/factory.py expert --task stack --seed 991050 --out outputs/stack_ep1 --check
```

### Step 3 — Multiply Clean Demos with ScheduleGen (`factory.py generate`)
Copy and adapt expert skills across randomized seeds headless (optional `--gui` for single-demo handover replay). **Use clean demos (`--category normal`) by default for training all 4 tasks.**
→ Deep-dive: **[ScheduleGen Internals](docs/EXPERT_AND_SCHEDULEGEN.md#schedulegen-multiplying-clean-demos-across-seeds)** · **[Corrective Demonstrations (handover-only recovery previews)](docs/CORRECTIVE_DEMONSTRATIONS.md)**

![ScheduleGen 4-Stage Pipeline](assets/media/arch/schedulegen_pipeline.svg)

```bash
python scripts/factory.py generate --task sorting --count 10 --workers 4 --seed 997300 --render --out outputs/sorting_10 --check
```

| GPU Class | VRAM | `--workers` | `--cert-envs` | `--render-envs` | `--vram-cap` | Notes |
|---|---:|---:|---:|---:|---:|---|
| **RTX 3090** | 24 GB | 4–6 | 4–8 | 1–4 | `20480` | Candidate (qualify locally) |
| **RTX 4090** | 24 GB | 6–8 | 4–8 | 2–4 | `20480` | Candidate (qualify locally) |
| **RTX 5090** | 32 GB | 8 | 1–16 | 1–16 | `28672` | **Reference qualified** (`handover` `N=16`) |
| **A100 40–80 GB** | 40–80 GB | 8–12 | 8–32 | *(verify RTX)* | `36864`–`73728` | Candidate (check OVRTX driver) |

### Step 4 — Export to LeRobot v3 (`factory.py export`)
Convert accepted trajectories into standard **[LeRobot v3](https://huggingface.co/docs/lerobot/)** format (or verify an existing dataset on CPU). Passing `--render` in Step 3 runs this automatically.
→ Deep-dive: **[Data & Clean100 Schema](docs/DATA_AND_CLEAN100.md)** · **[Quality Report](docs/FACTORY_QUALITY_REPORT.md)**

```bash
python scripts/factory.py export --task box --format lerobot --source-run outputs/box_10 --out outputs/box_lerobot_v3 --check
python scripts/factory.py export --task handover --format verify --source-run outputs/handover_10 --check
```

**Data & Prompt Contract (What Every Policy Reads):**

| Field / File | Format | ACT / Diffusion | Cosmos3-Edge / VLAs |
|---|---|---|---|
| **3 MP4 streams** | `videos/observation.images.{overview,left_wrist,right_wrist}/chunk-000/*.mp4` (`480×480 @ 20 Hz`) | Yes | Yes |
| **`observation.state`** | `data/chunk-000/file-000.parquet` (`12D` measured rad: left 6, right 6) | Yes | Yes |
| **`action`** | `data/chunk-000/file-000.parquet` (`12D` absolute joint-target rad) | Yes | Yes |
| **Task prompt** | `meta/tasks.parquet` (`task` string column) | Ignored (single-task) | **Required** (must match training prompt) |

Exact prompts written to `meta/tasks.parquet`:
- **`handover`:** `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."`
- **`stack`:** `"Concurrently place the blue base cube with the right arm while the left arm grasps and pre-stages the red cube, stack the red cube onto the measured blue base while the right arm concurrently acquires the green cube (via direct pick or cross-side handover), then stack the green cube onto the measured 2-cube tower and retreat both arms home."`
- **`sorting`:** `"Match colors: Red->Center, Blue->Right, Green->Left"` *(dynamic via `format_multicolor_sort_prompt(color_to_bin)`)*
- **`box`:** `"Both arms lift the open handled box together, move it straight forward onto the centered green shelf without spilling any contents, release and return home."`

### Step 5 — Train Policies (`factory.py train`)
Train **ACT**, **SmolVLA**, **Diffusion**, or **Cosmos3-Edge** fresh on any of the 4 tasks (pass `--profile laptop_8gb --max-updates 50` on 8 GB GPUs for bounded ACT/SmolVLA probes; Diffusion is `HOLD` on `laptop_8gb`). Baseline models train on **Clean100** (handover recovery data is separate: **[Corrective Demonstrations](docs/CORRECTIVE_DEMONSTRATIONS.md)**).
→ Deep-dives: **[Training Recipes (What Worked & What Breaks)](docs/TRAINING_RECIPES.md)** · **[Cosmos3-Edge Rank32](docs/COSMOS3_EDGE_RANK32.md)** · **[Cloud Training](docs/CLOUD_TRAINING.md)**

```bash
# Ubuntu RTX 5090 — Cosmos3-Edge R32 LoRA
python scripts/factory.py train --task handover --model cosmos --data-profile fresh \
  --dataset outputs/handover_10/dataset/lerobot_v3_dataset \
  --manifest outputs/handover_10/dataset/sha256_manifest.json \
  --manifest-sha <MANIFEST_SHA> --hub-cache /path/to/hf/hub \
  --updates 1000 --save-every-applied 500 --out outputs/cosmos_handover --check

# Native Windows 11 RTX 4070 8 GB — guarded SmolVLA probe (B8x2, eff=16, PyAV fallback)
.\.venv-cpu\Scripts\python.exe scripts\factory.py train --task handover --model smolvla `
  --profile laptop_8gb --max-updates 50 --video-backend pyav `
  --lerobot-python .\.venv-train\Scripts\python.exe `
  --dataset outputs\handover_5\dataset\lerobot_v3_dataset --repo-id local/so101-handover `
  --out outputs\win_smolvla_probe --check
```

| GPU Class | VRAM | ACT (`phys × accum`) | Diffusion (`batch`) | Cosmos3-Edge (`phys × accum`) | Key Knobs |
|---|---:|---|---|---|---|
| **RTX 3090** | 24 GB | `16 × 6` (eff `96`) | `32`–`48` | `2 × 4` (eff `8`) | BF16 (+ FP32 loss for ACT), LoRA r32 / EMA |
| **RTX 4090** | 24 GB | `24 × 4` (eff `96`) | `48`–`64` | `2 × 4`–`4 × 2` (eff `8`) | BF16 (+ FP32 loss for ACT), LoRA r32 / EMA |
| **RTX 5090** | 32 GB | **`24 × 4`** (`~9.1 GiB`) | **`64 × 1`** (`~18.5 GiB`) | **`4 × 2`** (**reference**) | BF16 (+ FP32 loss for ACT), LoRA r32 / PowerEMA |
| **A100 40–80 GB** | 40–80 GB | `32 × 3` / `48 × 2` | `64 × 1`+ | `4 × 2` / `8 × 1` | BF16 (+ FP32 loss for ACT), LoRA r32 / PowerEMA |

> **VLAs (GR00T N1.7, π0.5, X-VLA):** Consume the **exact same LeRobot v3 export** above. **X-VLA v5 12K PowerEMA** is complete (`24/40` RW & `24/40` Strict1050, `57.78 ms` mean); GR00T N1.7 and π0.5 adapters remain in progress — see **[VLA/WAM Adapters](docs/VLA_WAM_ADAPTERS.md)** and **[X-VLA Recipe](docs/recipes/xvla.md)**.

### Step 6 — Evaluate (`factory.py evaluate`) & Published Benchmarks
Evaluate closed-loop on `dev4`, `dev8`, or the 40-seed **`locked40`** cohort (`20` nominal `5000..5019` + `20` randomized `5100..5119`).
→ Deep-dives: **[Evaluation & Results (Wiring `stack`/`sorting`/`box` Eval)](docs/EVALUATION_AND_RESULTS.md)** · **[Reproducibility](docs/REPRODUCIBILITY.md)**

```bash
python scripts/factory.py evaluate --task handover --model cosmos --split locked40 \
  --checkpoint /path/to/ema_bundle --dataset /path/to/clean100 \
  --hub-cache /path/to/hf/hub --lerobot-python /path/to/train/python --out outputs/eval_cosmos_40 --check
```

**Flagship Benchmark — `handover` (`Clean100`, `locked40`, Simulation Only):**
- **`RW1650 + retreat` (Primary, SIM):** Complete pickup, lift, mid-air handover, basket settle, and 3 s resting + both arms home within **82.5 s** (`1,650` steps); slip logged, all hard guards active (`3.35 Nm` torque, forbidden/distractor contacts, camera clearance, drop).
- **`Strict1050` (Secondary, SIM):** Same full task + 3 s home dwell within **52.5 s** (`1,050` steps); slip `>5 mm` or `>10°` fails strict.

| Policy (Frozen EMA) | `RW1650 + retreat` (Nom / Rnd) | `Strict1050` (Nom / Rnd) | Training Exposure (Sample Efficiency) | Policy Latency (`mean / p95`, vs `400 ms`) |
|---|---:|---:|---:|---:|
| **[Cosmos3-Edge R32 EMA](docs/recipes/cosmos3_edge.md)** | **29/40 (72.5%)** (17/12) | **28/40 (70.0%)** (17/11) | **`~256K` draws (`3.37` passes)** | `648.97 / 776.32 ms` (`1.62×` — > `400 ms` budget) |
| **[Diffusion 28K EMA](docs/recipes/diffusion.md)** | **28/40 (70.0%)** (17/11) | **28/40 (70.0%)** (17/11) | **`1.792M` draws (`~22` passes)** | **`56.51 / 63.60 ms`** (**`0.14×` RT**) |
| **[SmolVLA 32K EMA](docs/recipes/smolvla.md)** | **26/40 (65.0%)** (16/10) | **25/40 (62.5%)** (16/9) | **`512K` draws (`6.20` passes)** | **`89.89 ms` (`98.52 ms` p95 · `0.22×` RT)** |
| **[X-VLA v5 12K PowerEMA](docs/recipes/xvla.md)** | **24/40 (60.0%)** (11/13) | **24/40 (60.0%)** (11/13) | **`192K` draws (`2.33` passes)** | **`57.78 ms` mean (`0.14×` RT)** |
| **[ACT Adaptive v2 EMA](docs/recipes/act.md)** | **20/40 (50.0%)** (8/12) | **18/40 (45.0%)** (7/11) | **`1.792M` draws (`~22.5` passes)** | **`21.50 / 22.03 ms`** (**`0.05×` RT**) |

*Simulation only — not a physical-robot benchmark. Training exposure and checkpoint selection differ across policies. Policy-only latency measured on RTX 5090 at `H=8` (`400 ms` chunk budget); see [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md#policy-only-latency--smoothness-rtx-5090-4-shared-seeds) and [Hardware & VRAM Audit](docs/HARDWARE_AND_PERFORMANCE.md) for smoothness/jerk and exact recovered train/eval VRAM.*

### Step 7 — Inspect & Compare in Eval Studio v3.1 (`factory.py studio`)
Launch the wide, zero-Node.js, strictly read-only web dashboard to filter `locked40` runs, click per-seed outcome chips, inspect **Policy & Training Recipe** cards, compare 2–4 models side by side, scrub `--record-videos failed` MP4s, and export a standalone HTML snapshot. Ships preloaded with **14** verified [`results/`](results/) `locked40` records (**11 of 14** with full 40-seed chips; **13 of 14** with recipe cards; **3** historical Diffusion runs are summary-only).
→ Deep-dive: **[Eval Studio v3.1 Guide](docs/EVAL_STUDIO.md)**

```bash
python scripts/factory.py studio --host 127.0.0.1 --port 8420
# Tip: pass --record-videos failed|passed|all on `factory.py evaluate` to save per-seed MP4s into <out>/videos/
```

### Verified Passing Closed-Loop Eval Previews (`locked40`, `Strict` + `RW+retreat`)

| Cosmos3-Edge R32 (Nominal `5002`) | Cosmos3-Edge R32 (Random `5100`) | Diffusion H32 (Nominal `5001`) |
|---|---|---|
| ![Cosmos seed 5002 pass](assets/media/eval/cosmos_seed5002_nom.gif) | ![Cosmos seed 5100 pass](assets/media/eval/cosmos_seed5100_rand.gif) | ![Diffusion seed 5001 pass](assets/media/eval/diffusion_seed5001_nom.gif) |

| Diffusion H32 (Random `5100`) | ACT Adaptive v2 (Random `5100`) | ACT Adaptive v2 (Random `5101`) |
|---|---|---|
| ![Diffusion seed 5100 pass](assets/media/eval/diffusion_seed5100_rand.gif) | ![ACT seed 5100 pass](assets/media/eval/act_seed5100_rand.gif) | ![ACT seed 5101 pass](assets/media/eval/act_seed5101_rand.gif) |

| SmolVLA 32K EMA (Nominal `5002`) | SmolVLA 32K EMA (Random `5101`) |
|---|---|
| ![SmolVLA seed 5002 pass](assets/media/eval/smolvla_seed5002_nom.gif) | ![SmolVLA seed 5101 pass](assets/media/eval/smolvla_seed5101_rand.gif) |

---

## Hugging Face Datasets & Model Repositories

| Artifact | Hugging Face Repo | Local Card |
|---|---|---|
| **Clean100 Dataset** (100 normal handover demos, causal12) | [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) | [Dataset Card](docs/hf_cards/DATASET_CARD_clean100.md) |
| **Corrective80 Dataset** (80 scripted recovery demos, separate) | [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) | [Corrective Docs & GIFs](docs/CORRECTIVE_DEMONSTRATIONS.md) |
| **Cosmos3-Edge R32 EMA** (adapter only; no base weights) | [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) | [Cosmos Recipe](docs/COSMOS3_EDGE_RANK32.md) |
| **Diffusion H32 EMA** (28K frozen EMA weights) | [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) | [Model Card](docs/hf_cards/MODEL_CARD_diffusion_28k_ema.md) |
| **SmolVLA 32K EMA** (32K frozen PowerEMA weights) | [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) | [SmolVLA Recipe](docs/recipes/smolvla.md) |
| **ACT Adaptive v2 EMA** (1.792M frozen EMA weights) | [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) | [Model Card](docs/hf_cards/MODEL_CARD_act_adaptive_1792k_ema.md) |

[Full documentation index](docs/README.md) · [Factory CLI](docs/FACTORY_CLI.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
