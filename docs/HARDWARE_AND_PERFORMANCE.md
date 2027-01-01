# Hardware, VRAM Audit & Performance Tuning

> [← Back to README](../README.md) · [Windows 11 Laptop Guide](WINDOWS11_LAPTOP_QUALIFICATION.md) · [Training Recipes](TRAINING_RECIPES.md) · [Eval Studio v3.1](EVAL_STUDIO.md)

The factory separates **CPU planning**, **GPU physics certification**, **GPU rendering/export**, and **policy training/evaluation**. Measured numbers come from RTX 5090 (`32 GiB`) reference receipts; unlogged fields are marked **`Not recorded`**. Units are strictly separated: **binary (`MiB` / `GiB`, base 1024)** vs **decimal (`MB` / `GB`, base 1000)**, **measured VRAM** vs **static analytical estimates**, and **policy-only latency** (vs `400 ms` `H=8` chunk budget). Zero simulator FPS benchmarks are published here.

**Metric Definitions (SIM Only):** **`RW1650+retreat`** = full task + 3 s home dwell within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`.

---

## 1. Verified 5-Model VRAM, Exposure & Latency Audit (RTX 5090, 32 GiB)

| Supported Model | Training Config | Duration | Train PyTorch `alloc / reserved` | Train Total GPU (`nvidia-smi`) | Eval Peak Total GPU (w/ N=16 Sim) | Policy Server VRAM | `locked40` `RW1650+retreat` / `Strict1050` | Policy Latency (`mean`, vs `400 ms`) |
|---|---|---|---|---|---|---|---|---|
| **Cosmos3-Edge R32 `36K` EMA** | `B4×2=8`, `36K` applied (`32K + 4K` tail, `~288K` draws, `3.79×`), `BF16` + grad ckpt | `24,808 s` base + tail | `19.57 GiB` tail / `19.72 GiB` base (`mem_gb`) | `Not recorded` | `24,275 MiB` (`23.71 GiB`) | `12,721 MiB` (`12.42 GiB`) | **`34/40` / `32/40`** (`36/40` basket) | `615.94 ms` (`1.54×` — > budget) |
| **Diffusion H32 `028000` EMA** | `B64×1`, `28K` updates (`1.792M` draws, `21.9×`), `BF16` | `~94 min` | `Not recorded` | `18,034–18,455 MiB` (`17.61–18.02 GiB`) | `15,678 MiB` (`15.31 GiB`) | `Not recorded` | **`28/40` / `28/40`** | **`56.51 ms`** (`0.14×` RT) |
| **SmolVLA `32K` EMA** | `B16×1`, `32K` updates (`512K` draws, `6.20×`), `BF16`, PowerEMA | `~75 min` | `5.98 GiB` (`mem_gb`) | `Not recorded` | `14,490 MiB` (`14.15 GiB`) | `906 MiB` (`0.88 GiB`) | **`26/40` / `25/40`** | **`89.89 ms`** (`0.22×` RT) |
| **X-VLA `v5 12K` PowerEMA** | `B4×4=16`, `12K` updates (`192K` draws, `2.33×`), FP32 master + `BF16` + PowerEMA, `wd=0` | `5,866 s` (`~97.8 min`) | `24,719 MiB` (`24.14 GiB`) / `25,120 MiB` (`24.53 GiB`) | `Not recorded` (`v4 8K`: `25,134 MiB`) | `17,247 MiB` (`16.84 GiB`) | `3,378 MiB` (`3.30 GiB`) | **`24/40` / `24/40`** | **`62.68 ms`** (`0.16×` RT, 4-seed) |
| **ACT Adaptive v2 EMA** | `B24×4=96`, `18,667` updates (`1.792M` draws, `22.5×`), `bf16_fp32loss` | `6,031 s` (`100.5 min`) | `9,100 MiB` (`8.89 GiB` reserved) | `12,104 MiB` (`11.82 GiB`) | `14,982 MiB` (`14.63 GiB`) | `714 MiB` (`0.70 GiB`) | **`20/40` / `18/40`** | **`21.50 ms`** (`0.05×` RT) |

## Platform Support Matrix

| Platform | Status | Notes |
|---|---|---|
| **Ubuntu Linux** | **Verified** (`RTX 5090 32 GiB`) | Full generation, export, training, `locked40` eval, Eval Studio |
| **Native Windows 11** | **HOLD — awaiting live laptop retest on latest commit** (`RTX 4070 8 GB`) | Stack, CUDA (`cu130`/`cu132`), and Eval Studio verified; live WDDM `C+G` guard, watchdog FD, Diffusion pointer, HWND proof, and pinned HF asset bootstrap ready for retest |
| **WSL2** | **CUDA-only** | Local `OVRTX` camera rendering is not supported under WSL2 |

---

## 2. GPU Tier Placement Guide (8 GB → 12–16 GB → 24 GB → 32 GiB → Cloud)

| GPU VRAM Tier | Data Factory Profile | ACT Adaptive v2 | SmolVLA | Diffusion H32 (`293.1M`) | Cosmos3-Edge R32 & X-VLA |
|---|---|---|---|---|---|
| **8 GB** *(RTX 4070 Laptop — HOLD)* | [`laptop_8gb`](../configs/data_factory_profiles/laptop_8gb.json) (`N=1`, `2` workers, `7,168 MiB` cap, `12/6 GiB` RAM) | *Candidate:* **`B8×12`** (`eff 96`, `bf16_fp32loss`, `--max-updates`) | *Candidate:* **`B8×2` or `B4×4`** (`eff 16`, `BF16` + PowerEMA, `--max-updates`) | **`HOLD`** (`5.86 GB` decimal / `5.46 GiB` binary static before activations) | Out of scope (train on 24–32 GiB / cloud) |
| **12–16 GB** | `canonical_n1` (qualify locally) | `B16×6` or `B24×4` (`eff 96`) | `B16×1` (`5.98 GiB` PyTorch) | Candidate `B16×4` / `B32×2` *(direct `lerobot-train`)* | Inference only (`Cosmos` server `12.42 GiB` / `12,721 MiB` needs headroom) |
| **24 GB** *(RTX 3090 / 4090)* | `canonical_n1` → `N=4–8` (qualify) | `B24×4` (`eff 96`) | `B16×1` | `B32×2` *(direct `lerobot-train`)* or `B48–64` | Cosmos `B2×4` *(direct `lerobot-train`)*; X-VLA `B2×8` *(tight)* |
| **32 GiB** *(RTX 5090 — **Verified**)* | `canonical_n16_32g` (`N=16`, `8` workers) | **`B24×4`** (`11.82 GiB` total) | **`B16×1`** (`5.98 GiB` PyTorch) | **`B64×1`** (`17.61–18.02 GiB` total) | **Cosmos `B4×2` (`19.72 GiB`) · X-VLA `B4×4` (`24.53 GiB` res.)** |
| **Cloud A100 40–80 GB / G4** | Train-only (check OVRTX driver for sim) | `B32×3` / `B48×2` | `B16×1`+ | `B64×1`+ | Comfortable (`Cosmos B8×1`, `X-VLA B8×2`) |

### Static Analytical Memory Estimate: Diffusion H32 (`293.1M` Params) on 8 GB

*(Analytical estimate only — excludes CUDA context, cuDNN workspace, and activations. Note decimal `GB` = `10⁹ B` vs binary `GiB` = `2³⁰ B`.)*
- FP32 master weights: `293.1M × 4 B = 1.17 GB` decimal (**`1.09 GiB`** binary)
- BF16 forward weights: `293.1M × 2 B = 0.59 GB` decimal (**`0.55 GiB`** binary)
- Gradients (BF16): `293.1M × 2 B = 0.59 GB` decimal (**`0.55 GiB`** binary)
- Adam 1st + 2nd moments (FP32): `293.1M × 8 B = 2.34 GB` decimal (**`2.18 GiB`** binary)
- EMA weights (FP32): `293.1M × 4 B = 1.17 GB` decimal (**`1.09 GiB`** binary)
- **Subtotal (static, zero activations):** **`5.86 GB` decimal (`5.46 GiB` binary)**

**Recommendation:** `scripts/factory.py train --model diffusion --profile laptop_8gb` intentionally fails closed (**`HOLD`**). Use **`12–16 GB+`** for Diffusion H32, and prefer **SmolVLA (`5.98 GiB` @ `B16`)** or **ACT Adaptive v2 (`B8×12`)** on 8 GB laptops.

---

## 3. CPU Profile Selection Tools (Safe Before GPU Work)

```bash
CUDA_VISIBLE_DEVICES="" python scripts/plan_factory_profile.py --profile configs/data_factory_profiles/laptop_8gb.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py hardware --json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py select-profile --target-gpu-vram-gib 32 --target-gpu-count 1 --preference max_throughput --json
```

[← Back to README](../README.md) · [Training Recipes](TRAINING_RECIPES.md)
