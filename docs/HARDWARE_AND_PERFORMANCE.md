# Hardware Compatibility Matrix, VRAM Audit & Performance Tuning

> [← Back to README](../README.md) · [Windows 11 Laptop Guide](WINDOWS11_LAPTOP_QUALIFICATION.md) · [Training Recipes](TRAINING_RECIPES.md) · [Eval Studio v3.1](EVAL_STUDIO.md)

The factory separates **CPU planning**, **GPU physics certification (Stage 1)**, **GPU 3-camera rendering/export (Stage 2)**, and **policy training/evaluation**. Measured numbers come from RTX 5090 (`32 GiB`) and RTX 4070 Laptop (`8 GB`, Stage-1 physics) reference receipts; unlogged fields are marked **`Not recorded`**. Units are strictly separated: **binary (`MiB` / `GiB`, base 1024)** vs **decimal (`MB` / `GB`, base 1000)**, **measured VRAM** vs **static analytical estimates**, **training VRAM** vs **inference/policy-server VRAM**, and **policy-only latency** (vs `400 ms` `H=8` chunk budget). Zero simulator FPS benchmarks are published here.

**Metric Definitions (SIM Only):** **`RW1650` Basket-Placement Success (Primary)** = full pickup, mid-air handover, and settled cube inside the basket within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`RW1650+retreat` (Retreat-Inclusive)** = same basket completion **plus** 3 s resting home dwell. **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`.

---

## 1. Top-Level Hardware Compatibility Matrix

| Workload / Platform | GPU VRAM | Host RAM | Status | Notes |
|---|---|---|---|---|
| **CPU tools, docs & Eval Studio v3.1** | None required | `16 GB` suggested *(verified on `32 GB`)* | **Verified** | Planning (`plan_only`), dataset verification, schema checks, and read-only Eval Studio (`CUDA_VISIBLE_DEVICES=""`) |
| **Native Windows 11 — handover physics (Stage 1)** | **`8 GB`** *(measured peak `5,185 MiB` on RTX 4070 Laptop)* | **`32 GB`** | **Verified** | Stage 1 physics certification + hard contact/torque guards pass within `7,168 MiB` VRAM cap (`--profile laptop_8gb`) |
| **Native Windows 11 — bounded 8 GB training (ACT / SmolVLA)** | **`8 GB`** *(ACT `4,558 MiB`, SmolVLA `5,137 MiB` peak driver GPU)* | **`32 GB`** *(`13.79` / `13.25 GiB` min free)* | **Verified** *(50-update probes)* | `c74a2c3`, PyAV, `Clean100`, `7,168 MiB` cap intact; offline `SmolVLMProcessor` (`num2words 0.5.14`) `PASS` |
| **Native Windows 11 — full 3-cam rendering (`view` / Stage 2)** | `12 GB` recommended | `48 GB` recommended (`64 GB` preferred) | **Experimental** *(not yet qualified on 32 GB RAM)* | A `32 GB` Windows 11 laptop hit the `6 GiB` free host-RAM guard during OVRTX rendering despite `< 6 GiB` VRAM usage |
| **Ubuntu Linux — full pipeline (smaller tier)** | `12–16 GB` starting recommendation | `32 GB` starting recommendation | **Lower tier unverified** | Ubuntu vs Windows host-RAM overhead has **not yet been independently measured** on a `32 GB` Ubuntu machine |
| **Ubuntu Linux — reference workstation** | **`32 GiB`** *(RTX 5090)* | **`64 GB`** | **Verified reference platform** | Full Stage 0/1/2 generation, LeRobot v3 export, all 5 supported policy recipes, `locked40` eval (`N=16`) |
| **Policy training (`ACT` / `SmolVLA` / `Diffusion` / `X-VLA` / `Cosmos3-Edge`)** | Model/recipe-dependent *(see Section 3)* | Recipe-dependent *(see Section 3)* | **CUDA-compatible** *(RTX 50-series not required)* | Determined by measured VRAM & CUDA compute capability; never treat inference/server VRAM as training VRAM |
| **WSL2** | CUDA-only | — | **Partial** | Local `OVRTX` camera rendering is **not supported** under WSL2 |

---

## 2. VRAM Tier Profiles (`8 / 12 / 16 / 24 / 32 GB`)

Implemented `--profile` flags in `configs/data_factory_profiles/` are **`laptop_8gb`**, **`canonical_n1`**, and **`canonical_n16_32g`**. The `12 / 16 / 24 GB` rows below are **hardware-tier recommendations** (not CLI `--profile` names).

`laptop_8gb` is **Verified** for CPU workflows, Stage-1 handover physics (`5,185 MiB`), and bounded 50-update ACT/SmolVLA training probes (`4,558` / `5,137 MiB`) on Windows 11 RTX 4070, and **Experimental for the complete rendering pipeline** (`view` / Stage 2 OVRTX on 32 GB RAM). Lower-resolution rendering overrides are **diagnostic-only** — canonical policy datasets and benchmarks stay at synchronized `480×480` across all 3 cameras.

| GPU VRAM Tier | Implemented `--profile` / Tier Label | Resolution & Envs | DataLoader Workers | ACT Adaptive v2 (`eff 96`) | SmolVLA (`eff 16`) | Diffusion H32 (`293.1M`) | X-VLA (`eff 16`) | Cosmos3-Edge R32 (`eff 8`) |
|---|---|---|---|---|---|---|---|---|
| **8 GB** *(RTX 4070 Laptop)* | [`--profile laptop_8gb`](../configs/data_factory_profiles/laptop_8gb.json) | `480×480`, `N=1` (`7,168 MiB` cap, `12/6 GiB` RAM) | `2` | **Bounded probe Verified:** `B8×12` (`3,624 MiB` PyTorch res. / `4,558 MiB` driver) | **Bounded probe Verified:** `B8×2` (`5,137 MiB` driver, `num2words 0.5.14`) | **`HOLD`** (`5.86 GB` decimal / `5.46 GiB` binary static before activations) | Out of scope for training | Out of scope for training |
| **12 GB** | *Hardware-tier recommendation* (`--profile canonical_n1` or custom flags) | `480×480`, `N=1–2` *(diag lower-res optional)* | `2–4` | *Untested candidate:* `B16×6` | *Untested candidate:* `B8×2` / `B16×1` | *Untested candidate:* `B16×4` *(direct `lerobot-train`)* | Out of scope for training | Out of scope *(server alone `12.42 GiB`)* |
| **16 GB** | *Hardware-tier recommendation* (`--profile canonical_n1` or custom flags) | `480×480`, `N=1–4` | `4` | *Untested candidate:* `B16×6` / `B24×4` | *Untested candidate:* `B16×1` (`5.98 GiB` PyTorch) | *Untested candidate:* `B32×2` *(direct `lerobot-train`)* | Inference only (`3.30 GiB` server) | Inference tight (`12.42 GiB` server) |
| **24 GB** *(e.g. RTX 3090 / 4090)* | *Hardware-tier recommendation* (`--profile canonical_n1` or custom flags) | `480×480`, `N=1–8` | `4–8` | *Untested candidate:* `B24×4` | *Untested candidate:* `B16×1` | *Untested candidate:* `B32×2` or `B48–64` | *Untested candidate:* `B2×8` *(tight vs `24.53 GiB` res. @ `B4×4`)* | *Untested candidate:* `B2×4` *(direct `lerobot-train`)* |
| **32 GiB** *(RTX 5090 — **Verified**)* | [`--profile canonical_n16_32g`](../configs/data_factory_profiles/canonical_n16_32g.json) | **`480×480`, `N=16`** | **`8`** | **Verified:** `B24×4` (`11.82 GiB` total) | **Verified:** `B16×1` (`5.98 GiB` PyTorch) | **Verified:** `B64×1` (`17.61–18.02 GiB` total) | **Verified:** `B4×4` (`24.53 GiB` PyTorch res.) | **Verified:** `B4×2` (`19.72 GiB` PyTorch base) |

*Cloud GPUs (A100 40–80 GB / L40S): **Untested candidates** for training all 5 supported models comfortably (verify OVRTX driver support separately if running Stage 2 rendering in the cloud).*

### Static Analytical Memory Estimate: Diffusion H32 (`293.1M` Params) on 8 GB

*(Analytical estimate only — excludes CUDA context, cuDNN workspace, and activations. Note decimal `GB` = `10⁹ B` vs binary `GiB` = `2³⁰ B`.)*
- FP32 master weights: `293.1M × 4 B = 1.17 GB` decimal (**`1.09 GiB`** binary)
- BF16 forward weights: `293.1M × 2 B = 0.59 GB` decimal (**`0.55 GiB`** binary)
- Gradients (BF16): `293.1M × 2 B = 0.59 GB` decimal (**`0.55 GiB`** binary)
- Adam 1st + 2nd moments (FP32): `293.1M × 8 B = 2.34 GB` decimal (**`2.18 GiB`** binary)
- EMA weights (FP32): `293.1M × 4 B = 1.17 GB` decimal (**`1.09 GiB`** binary)
- **Subtotal (static, zero activations):** **`5.86 GB` decimal (`5.46 GiB` binary)**

**Recommendation:** `scripts/factory.py train --model diffusion --profile laptop_8gb` intentionally fails closed (**`HOLD`**). Use **`12–16 GB+`** for Diffusion H32, and prefer **SmolVLA (`5.98 GiB` PyTorch @ `B16`)** or **ACT Adaptive v2 (`B8×12`)** for 8 GB training probes.

---

## 3. Per-Model Measured Requirements Table (`Clean100`, `locked40`, SIM Only)

Every training number below is measured on the **Ubuntu RTX 5090 (`32 GiB` VRAM, `64 GB` RAM)** reference workstation. **Policy Server VRAM** is inference-only and MUST NOT be confused with training VRAM.

| Supported Model | Measured `RW1650` Basket / `+retreat` / `Strict1050` | Train Hardware & Config | Wall Duration | Train PyTorch `alloc / res.` | Train Total GPU (`nvidia-smi`) | Train Host RAM | Eval Peak w/ `N=16` Sim | Policy Server VRAM *(inference only)* | Minimum Tested | Recommended | Untested Candidate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Cosmos3-Edge R32 `36K` EMA** | **`36/40`** / `34/40` / **`32/40`** | RTX 5090 `32 GiB`, `B4×2=8`, `BF16` + grad ckpt | `24,808 s` base (`6h 53m 28s`) + `3,040 s` tail (`50m 40s`) = **`27,848 s` (`7h 44m 08s`)** | `19.57 GiB` tail / `19.72 GiB` base (`mem_gb`) | `Not recorded` | `Not recorded` | `24,275 MiB` (`23.71 GiB`) | `12,721 MiB` (`12.42 GiB`) | `32 GiB` RTX 5090 (`B4×2`) | `32 GiB+` VRAM, `64 GB` RAM | `24 GB` (`B2×4` direct `lerobot-train`) |
| **Diffusion H32 `028000` EMA** | **`28/40`** / `28/40` / **`28/40`** | RTX 5090 `32 GiB`, `B64×1`, `BF16` | `5,611 s` active (`~94 min` incl. init) | `Not recorded` | `18,034–18,455 MiB` (`17.61–18.02 GiB`) | `Not recorded` | `15,678 MiB` (`15.31 GiB`) | `Not recorded` | `32 GiB` RTX 5090 (`B64×1`) | `24–32 GiB` VRAM, `32–64 GB` RAM | `12–16 GB` (`B16×4`/`B32×2` direct `lerobot-train`); `8 GB` **`HOLD`** |
| **SmolVLA `32K` EMA** | **`26/40`** / `26/40` / **`25/40`** | RTX 5090 `32 GiB`, `B16×1`, `BF16` + PowerEMA | `~75 min` | `5.98 GiB` (`mem_gb`) | `Not recorded` | `Not recorded` | `14,490 MiB` (`14.15 GiB`) | `906 MiB` (`0.88 GiB`) | `8 GB` RTX 4070 *(50-update probe: `5,137 MiB` driver)*; `32 GiB` RTX 5090 *(full `32K`)* | `12–16 GB+` VRAM, `32 GB+` RAM | `12–24 GB` full `32K` run |
| **X-VLA `v5 12K` PowerEMA** | **`24/40`** / `24/40` / **`24/40`** | RTX 5090 `32 GiB`, `B4×4=16`, FP32 master + `BF16` + PowerEMA | `5,866 s` (`~97.8 min`) | `24,719 MiB` (`24.14 GiB`) / `25,120 MiB` (`24.53 GiB`) | `Not recorded` (`v4 8K`: `25,134 MiB`) | `Not recorded` | `17,247 MiB` (`16.84 GiB`) | `3,378 MiB` (`3.30 GiB`) | `32 GiB` RTX 5090 (`B4×4`) | `32 GiB+` VRAM, `64 GB` RAM | `24 GB` (`B2×8`, tight) |
| **ACT Adaptive v2 EMA** | **`20/40`** / `20/40` / **`18/40`** | RTX 5090 `32 GiB`, `B24×4=96`, `bf16_fp32loss` | `6,031 s` (`100.5 min`) | `9,100 MiB` (`8.89 GiB` res.) | `12,104 MiB` (`11.82 GiB`) | `Not recorded` | `14,982 MiB` (`14.63 GiB`) | `714 MiB` (`0.70 GiB`) | `8 GB` RTX 4070 *(50-update probe: `3,624` PyTorch res. / `4,558 MiB` driver)*; `32 GiB` RTX 5090 *(full `1.792M`)* | `16–24 GB+` VRAM, `32 GB+` RAM | `12–24 GB` full `1.792M` run |

#### Verified Windows 11 RTX 4070 8 GB Bounded Training Probes (`c74a2c3`, PyAV, `Clean100`, `7,168 MiB` Cap Intact)

| Probe | Config | Result | PyTorch Reserved | Peak Driver GPU | Min Free Host RAM | Wall Time / Speed | Checkpoint |
|---|---|---|---:|---:|---:|---|---|
| **ACT Adaptive v2** | `B8×12=96`, `50` updates (`4,800` draws) | **PASS** | `3,624 MiB` | `4,558 MiB` | `13.79 GiB` | `152.57 s` (`0.384 updates/s` train) | Real EMA saved |
| **SmolVLA** | `B8×2=16`, `50` updates (local snapshot) | **PASS** | `Not measured` | `5,137 MiB` | `13.25 GiB` | `65.99 s` (`1.16 steps/s` avg / `~2.1` steady-state) | Real EMA saved |
| **Offline `SmolVLMProcessor`** | `num2words==0.5.14`, `local_files_only=True` | **PASS** | — | — | — | — | — |

*Policy-only latencies at `H=8` (`400 ms` chunk budget, cohorts labeled — never compared across mixed cohorts): **`4-seed preview` mean/p95:** ACT `21.50 / 22.03 ms`, Diffusion `56.51 / 63.60 ms`, X-VLA `62.68 / 65.07 ms`, SmolVLA `94.28 / 98.52 ms`, Cosmos3-Edge `36K` `615.94 / 648.50 ms` (`1.54× / 1.62×` > `400 ms`). **`locked40` mean/p50:** X-VLA `57.78 / 57.74 ms`, SmolVLA `89.89 / 89.10 ms`.*

---

## 4. OVRTX Host-RAM Initialization Audit & Stage-2-Only Retry

Read-only code audit of `scripts/preview_native_scene.py`, `src/bimanual_so101/data/batched_factory.py`, `src/bimanual_so101/sim/presets.py`, and installed Isaac Lab 3.1.0 `OVRTXRendererCfg`:

1. **No Stage 1 → Stage 2 buffer carryover:** `scripts/run_two_stage_factory.py` executes Stage 1 (physics certification) and Stage 2 (OVRTX rendering) in **separate isolated child subprocesses** (`_dispatch_stage_owned`), so Stage 1 scene memory is fully released by the OS before Stage 2 launches.
2. **Single USD load & bounded `N_r=1` streaming:** `run_stage2_batched_render_and_export` launches one `SimulationContext` + `InteractiveScene` per Stage 2 process, loads one wave of certified `.npz` episodes (`N_r=1` on `laptop_8gb`), and streams rendered RGB frames straight into FFmpeg (`StreamingMP4Writer`) without caching whole-episode RGB tensors in host RAM.
3. **Available `OVRTXRendererCfg` knobs:** Inspected fields are `async_rendering`, `temp_usd_dir`, `log_level`, `log_file_path`, `log_to_terminal`, `enable_shadows`, `motion_bvh`, and segmentation flags. Isaac Lab 3.1.0 does **not** expose a host-RAM shader-cache eviction cap on `OVRTXRendererCfg`.
4. **Honest status on 32 GB hosts:** Ubuntu vs Windows host-RAM overhead during OVRTX initialization has **not yet been independently measured** on a `32 GB` Ubuntu machine. Targeting **`>= 24 GiB` available host RAM** before Stage 2 is a **conservative next test** — **not** a proven minimum requirement.

### Retrying Stage 2 Rendering Alone (Preserving Stage 1 Certification)

When Stage 1 passes and Stage 2 stops on a host-RAM guard (or any other Stage-2 guard), `stage1_cert/stage1_cert_receipt.json` and `stage1_owner_provenance.json` remain strictly preserved untouched (`owner_receipt.json` sets `"stage1_preserved": true` and prints a `stage2_retry_hint`). Retry Stage 2 **without** re-running Stage 1:

```bash
# Preferred high-level alias
python scripts/factory.py generate --task handover --resume-stage2 outputs/handover_10 --out outputs/handover_10_s2retry --check

# Equivalent export subcommand
python scripts/factory.py export --task handover --format lerobot --source-run outputs/handover_10 --out outputs/handover_10_s2retry --check
```

Direct lower-level runner alias: `python scripts/run_two_stage_factory.py --mode stage2_render_only ...` (canonical alias for `--mode stage2_only`).

---

## 5. CPU Profile Selection Tools (Safe Before GPU Work)

```bash
CUDA_VISIBLE_DEVICES="" python scripts/plan_factory_profile.py --profile configs/data_factory_profiles/laptop_8gb.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py hardware --json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py select-profile --target-gpu-vram-gib 32 --target-gpu-count 1 --preference max_throughput --json
```

[← Back to README](../README.md) · [Training Recipes](TRAINING_RECIPES.md)
