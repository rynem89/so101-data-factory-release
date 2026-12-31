# Hardware, VRAM Audit & Performance Tuning

> [← Back to README](../README.md) · [Windows 11 Laptop Guide](WINDOWS11_LAPTOP_QUALIFICATION.md) · [Training Recipes](TRAINING_RECIPES.md) · [Eval Studio v3.1](EVAL_STUDIO.md)

The factory separates **CPU planning**, **GPU physics certification**, **GPU rendering/export**, and **policy training/evaluation**. All measurements below are verified RTX 5090 (32 GiB) reference receipts (read-only audit); unlogged fields are marked **`Not recorded`** (never estimated as measured). Zero simulator FPS benchmarks are published here.

---

## 1. Verified 5-Model VRAM & Training Exposure Audit (RTX 5090, 32 GiB)

| Model | Training Config | Duration | Train PyTorch `mem_gb` / Reserved | Train Total GPU (`nvidia-smi`) | Eval Peak Total GPU (w/ N=16 Sim) | Policy Server VRAM | `locked40` `RW1650+retreat` / `Strict1050` |
|---|---|---|---|---|---|---|---|
| **Cosmos3-Edge R32 `064000`** | `B4×2=8`, `32K` applied (`~256K` draws, `3.37×`), `BF16` + grad ckpt | `24,808 s` (`6h 53m`) | **`19.72 GiB`** (`19.70–19.72 GiB` all legs) | `Not recorded` | **`24,561 MiB`** (`24.0 GiB`) | **`13,123 MiB`** (`12.8 GiB`) | **`29/40`** / **`28/40`** |
| **Diffusion H32 `028000` EMA** | `B64×1`, `28K` updates (`1.792M` draws, `21.9×`), `BF16` | `~94 min` (`~109 min` to 32K) | `Not recorded` | **`18,034–18,455 MiB`** (`18,050` @ 28K) | **`15,678 MiB`** (`15.3 GiB`) | `Not recorded` | **`28/40`** / **`28/40`** |
| **SmolVLA `32K` EMA** | `B16×1`, `32K` updates (`512K` draws, `6.20×`), `BF16`, PowerEMA | `~75 min` (`1h 52m 51s` to 48K) | **`5.98 GiB`** (`5.97–5.98` @ `B16`) | `Not recorded` | **`14,490 MiB`** (`14.15 GiB`) | **`906 MiB`** (`0.88 GiB`) | **`26/40`** / **`25/40`** |
| **ACT Adaptive v2 EMA** | `B24×4=96`, `18,667` updates (`1.792M` draws, `22.5×`), `bf16_fp32loss` | `100.5 min` (`6,031 s`) | **`9,100 MiB`** (`8.89 GiB` reserved) | **`12,104 MiB`** (`11.82 GiB` cap sweep) | **`14,982 MiB`** (`14.6 GiB`) | **`714 MiB`** (`0.70 GiB`) | **`20/40`** / **`18/40`** |
| **X-VLA `auto` (`3K` / `8K`)** | `B4×4=16`, FP32 master + `BF16` autocast, `wd=0` | `18.3 min` (`3K`), `+42.2 min` (`8K`) | **`21,360 MiB`** alloc / **`22,152 MiB`** res. | **`24,574–25,943 MiB`** (`25,134` @ 8K) | **`17,347 MiB`** (`16.9 GiB`, `3K`) | **`3,378 MiB`** (`3.30 GiB`) | `3K`: **`16/40`** / **`13/40`** · `8K`: `dev4 3/4` *(locked40 in progress)* |

## Platform Support Matrix

| Platform | Status | Notes |
|---|---|---|
| **Ubuntu Linux** | **Verified** (`RTX 5090 32 GB`) | Full generation, export, training, `locked40` eval, Eval Studio |
| **Native Windows 11** | **Partially tested** (`RTX 4070 8 GB`) | Stack, CUDA (`cu130`/`cu132`), and Eval Studio verified; physical sim & 8 GB training qualification in progress |
| **WSL2** | **CUDA-only** | Local `OVRTX` camera rendering is not supported under WSL2 |

---

## 2. GPU Tier Placement Guide (8 GB → 12–16 GB → 24 GB → 32 GB → Cloud)

| GPU VRAM Tier | Data Factory Profile | ACT Adaptive v2 | SmolVLA | Diffusion H32 (`293.1M`) | Cosmos3-Edge R32 & X-VLA |
|---|---|---|---|---|---|
| **8 GB** (e.g. RTX 4070 Laptop — *Candidate, awaiting physical test*) | [`laptop_8gb`](../configs/data_factory_profiles/laptop_8gb.json) (`N=1`, `2` workers, `7,168 MiB` cap, `12/6 GiB` RAM) | *Candidate:* **`B8×12` or `B12×8`** (`eff 96`, `bf16_fp32loss`) | *Candidate:* **`B8×2` or `B4×4`** (`eff 16`, `BF16` + PowerEMA) | Tight/activation-bound (`~5.86 GiB` static before activations) | Out of scope (train on 24–32 GB / cloud) |
| **12–16 GB** | `canonical_n1` (qualify locally) | `B16×6` or `B24×4` (`eff 96`) | `B16×1` (`5.98 GiB` PyTorch) | Candidate `B16×4` / `B32×2` (`eff 64`) | Inference only (`Cosmos` server `12.8 GiB` needs headroom) |
| **24 GB** (RTX 3090 / 4090) | `canonical_n1` → `N=4–8` (qualify) | `B24×4` (`eff 96`) | `B16×1` | `B32×2` or `B48–64` | Cosmos `B2×4` (tight); X-VLA `B2×8` (tight) |
| **32 GB** (RTX 5090 — **Verified**) | `canonical_n16_32g` (`N=16`, `8` workers) | **`B24×4`** (`12.1 GiB` total) | **`B16×1`** (`5.98 GiB` PyTorch) | **`B64×1`** (`18.1–18.5 GiB` total) | **Cosmos `B4×2` (`19.72 GiB`) · X-VLA `B4×4` (`25.1 GiB` total)** |
| **Cloud A100 40–80 GB / G4** | Train-only (check OVRTX driver for sim) | `B32×3` / `B48×2` | `B16×1`+ | `B64×1`+ | Comfortable (`Cosmos B8×1`, `X-VLA B8×2`) |

### Honest CPU Memory-Budget Audit: Diffusion H32 (`293.1M` Params) on 8 GB

Static memory before **any** visual/U-Net activations:
- FP32 master weights: `293.1M × 4 B ≈ 1.17 GiB`
- BF16 forward weights: `293.1M × 2 B ≈ 0.59 GiB`
- Gradients (BF16): `293.1M × 2 B ≈ 0.59 GiB`
- Adam 1st + 2nd moments (FP32): `293.1M × 8 B ≈ 2.34 GiB`
- EMA weights (FP32): `293.1M × 4 B ≈ 1.17 GiB`
- **Subtotal (static, zero activations):** **`~5.86 GiB`**

That leaves under `~1.3–2.0 GiB` for CUDA context, cuDNN workspace, and 3× ResNet-18 + 1D U-Net activations on an 8 GB card. **Recommendation:** treat Diffusion H32 as **`12–16 GB+`** (or test `B4 × accum 16` only as an unqualified experiment), and prefer **SmolVLA (`5.98 GiB` @ `B16`)** and **ACT Adaptive v2 (`B8×12` / `B12×8`)** on 8 GB laptops.

---

## 3. CPU Profile Selection Tools (Safe Before GPU Work)

```bash
CUDA_VISIBLE_DEVICES="" python scripts/plan_factory_profile.py --profile configs/data_factory_profiles/laptop_8gb.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py hardware --json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py select-profile --target-gpu-vram-gib 32 --target-gpu-count 1 --preference max_throughput --json
```

See [Windows 11 Laptop Qualification Guide](WINDOWS11_LAPTOP_QUALIFICATION.md) for the native RTX 4070 8 GB PowerShell walkthrough, and [Cloud Training](CLOUD_TRAINING.md) for A100/G4 training.

[← Back to README](../README.md) · [Training Recipes](TRAINING_RECIPES.md)
