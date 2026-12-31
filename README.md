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

## 3-Step Install (CPU First)

Requires Python 3.12, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` / `ffprobe`. Keep `.venv-sim` and `.venv-train` separate because their PyTorch versions differ. See [Quickstart](docs/QUICKSTART.md), [Environment](docs/ENVIRONMENT.md), and [Hardware & VRAM Audit](docs/HARDWARE_AND_PERFORMANCE.md).

### Ubuntu Linux (Verified — Reference RTX 5090 32 GB)

```bash
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory && cd so101-data-factory
uv venv --python 3.12 .venv-cpu && source .venv-cpu/bin/activate && uv pip install -e .
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" && python scripts/so101_factory.py doctor && python scripts/factory.py list
```

### Windows 11 Native (Proposed — Awaiting RTX 4070 8 GB Test)

PowerShell native setup — full walkthrough in **[Windows 11 Laptop Qualification Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md)** (check NVIDIA driver `R580 >= 582.41` or `R595 >= 595.97` for KB5074109 Vulkan stability):

```powershell
git clone https://github.com/rynem89/so101-data-factory-release so101-data-factory; cd so101-data-factory
uv venv --python 3.12 .venv-cpu; .\.venv-cpu\Scripts\Activate.ps1; uv pip install -e .
$env:PYTHONPATH="$PWD\src"; $env:CUDA_VISIBLE_DEVICES=""; python scripts\check_env.py; python scripts\factory.py list
```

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
Train **ACT**, **Diffusion**, or **Cosmos3-Edge** fresh on any of the 4 tasks. Baseline models train on **Clean100** (handover recovery data is separate: **[Corrective Demonstrations](docs/CORRECTIVE_DEMONSTRATIONS.md)**).
→ Deep-dives: **[Training Recipes (What Worked & What Breaks)](docs/TRAINING_RECIPES.md)** · **[Cosmos3-Edge Rank32](docs/COSMOS3_EDGE_RANK32.md)** · **[Cloud Training](docs/CLOUD_TRAINING.md)**

```bash
python scripts/factory.py train --task handover --model cosmos --data-profile fresh \
  --dataset outputs/handover_10/dataset/lerobot_v3_dataset \
  --manifest outputs/handover_10/dataset/sha256_manifest.json \
  --manifest-sha <MANIFEST_SHA> --hub-cache /path/to/hf/hub \
  --updates 1000 --save-every-applied 500 --out outputs/cosmos_handover --check
```

| GPU Class | VRAM | ACT (`phys × accum`) | Diffusion (`batch`) | Cosmos3-Edge (`phys × accum`) | Key Knobs |
|---|---:|---|---|---|---|
| **RTX 3090** | 24 GB | `16 × 6` (eff `96`) | `32`–`48` | `2 × 4` (eff `8`) | BF16 (+ FP32 loss for ACT), LoRA r32 / EMA |
| **RTX 4090** | 24 GB | `24 × 4` (eff `96`) | `48`–`64` | `2 × 4`–`4 × 2` (eff `8`) | BF16 (+ FP32 loss for ACT), LoRA r32 / EMA |
| **RTX 5090** | 32 GB | **`24 × 4`** (`~9.1 GiB`) | **`64 × 1`** (`~18.5 GiB`) | **`4 × 2`** (**reference**) | BF16 (+ FP32 loss for ACT), LoRA r32 / PowerEMA |
| **A100 40–80 GB** | 40–80 GB | `32 × 3` / `48 × 2` | `64 × 1`+ | `4 × 2` / `8 × 1` | BF16 (+ FP32 loss for ACT), LoRA r32 / PowerEMA |

> **VLAs (GR00T N1.7, π0.5, X-VLA):** Consume the **exact same LeRobot v3 export** above. Adapter recipes and benchmark results are **actively in progress** — see **[VLA/WAM Adapters](docs/VLA_WAM_ADAPTERS.md)**.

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
| **[Cosmos3-Edge R32 EMA](docs/recipes/cosmos3_edge.md)** | **29/40 (72.5%)** (17/12) | **28/40 (70.0%)** (17/11) | **`~256K` draws (`3.37` passes)** | `648.97 / 776.32 ms` (`1.62×`) |
| **[Diffusion 28K EMA](docs/recipes/diffusion.md)** | **28/40 (70.0%)** (17/11) | **28/40 (70.0%)** (17/11) | **`1.792M` draws (`~22` passes)** | **`56.51 / 63.60 ms`** (**`0.14×` RT**) |
| **[SmolVLA 32K EMA](docs/recipes/smolvla.md)** | **26/40 (65.0%)** (16/10) | **25/40 (62.5%)** (16/9) | **`512K` draws (`6.20` passes)** | **`89.89 ms` (`98.52 ms` p95 · `0.22×` RT)** |
| **[ACT Adaptive v2 EMA](docs/recipes/act.md)** | **20/40 (50.0%)** (8/12) | **18/40 (45.0%)** (7/11) | **`1.792M` draws (`~22.5` passes)** | **`21.50 / 22.03 ms`** (**`0.05×` RT**) |
| **[X-VLA (`auto`)](docs/recipes/xvla.md)** | `3K`: **16/40 (40.0%)** (10/6) · `8K`: `dev4 3/4` | `3K`: **13/40 (32.5%)** | `48K` (`3K`) / `128K` (`8K`) | **`57.64 ms` mean** (`0.14×` RT) |

*Simulation only — not a physical-robot benchmark. Training exposure and checkpoint selection differ across policies. Policy-only latency measured on RTX 5090 at `H=8` (`400 ms` chunk budget); see [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md#policy-only-latency--smoothness-rtx-5090-4-shared-seeds) and [Hardware & VRAM Audit](docs/HARDWARE_AND_PERFORMANCE.md) for smoothness/jerk and exact recovered train/eval VRAM.*

### Step 7 — Inspect & Compare in Eval Studio v3.1 (`factory.py studio`)
Launch the wide, zero-Node.js, strictly read-only web dashboard to filter `locked40` runs, click all 40 per-seed outcome chips, inspect **Policy & Training Recipe** cards, compare 2–4 models side by side, scrub `--record-videos failed` MP4s, and export a standalone HTML snapshot. Ships preloaded with verified [`results/`](results/) records.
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
