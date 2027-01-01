# Current Status — Four Rigid Bimanual Tasks

> [← Back to README](README.md) · [Quickstart](docs/QUICKSTART.md) · [Tasks & Demo Workflow](docs/TASKS_AND_DEMO_WORKFLOW.md)

All results are **simulation only** on **Isaac Lab 3.1.0 + Newton 1.9.0** (`OVPhysX` physics + `OVRTX` path-traced cameras) with dual SO-101 arms. External robot USD geometry and pretrained base models are downloaded separately from their upstream providers.

| Task | Status | Notes |
|---|---|---|
| **`handover`** (`cube_handover_v1`) | **Verified end-to-end (flagship)** | Clean cohorts + optional handover-only corrective cohorts, LeRobot v3 export, static/moving GUI, and `locked40` closed-loop learned-policy benchmarks (`Cosmos3-Edge`, `Diffusion`, `SmolVLA`, `X-VLA`, `ACT`). |
| **`stack`** (`cooperative_stack_bimanual_v1`) | **10-demo live GPU run: `5/10` accepted & exported (`6,651` frames)** | Verified in `factory_verify10_20270101` (`seeds 992000, 992002, 992004, 992006, 992008`); Stage 1/2 certification, LeRobot v3 export, and static camera inspection. *(Generation/export only — no closed-loop policy benchmark yet.)* |
| **`sorting`** (`multicolor_cube_sort_v1`) | **10-demo live GPU run: `6/10` certified & exported (`11,863` frames)** | Stage-1 receipt SHA `9943207fe3f65e5df87051ffe860bce7ffa6a06d3f8137fc2a28ad29d8e2266d`, Stage-2 dataset manifest SHA `47c4f5f628d8cba16db4ffb5d6e858abd4f58674742c08100d8c3222739217f2`, peak VRAM `12,013 MiB`, `35.95 GiB` min free RAM; zero guard weakening. *(Generation/export only — no closed-loop policy benchmark yet.)* |
| **`box`** (`handled_loaded_box_source_v1`) | **10-demo live GPU run: `6/10` accepted & exported (`5,058` frames)** | Verified in `factory_verify10_20270101` (4 rejected by strict guards); per-tick rigid-body Cartesian IK keeps handle span error `<0.001 mm`. *(Generation/export only — no closed-loop policy benchmark yet.)* |

## Public Hugging Face Repositories (Ungated, `v1.0.x`)

- **Clean100 dataset (100 normal handover demos, causal12):** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) (`6bae37894048da30b177a68b61eb9721a7e7a59a`)
- **Corrective80 dataset (80 handover recovery demos, separate):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) (`afa009217e98c91b33700ac8cddc23e5b0567a67`)
- **Assets pack (`portable_dual_assets` 75.41 MiB + `handled_box_source_bundle` 52.48 MiB):** [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) (`1fb06e073937dbce5c363fd9750130aac0e85bff`)
- **Cosmos3-Edge R32 `36K` EMA adapter (`34/40` RW+retreat, `36/40` RW basket, `32/40` Strict1050, `29/40` Strict900):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (`1740283f4fbf3265c88364e99b94faa6b378cabc`)
- **Diffusion H32 EMA (`28/40` RW, `28/40` Strict1050):** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) (`8a390a162713dbf36a454667e4373f2839cd2646`)
- **SmolVLA 32K EMA (`26/40` RW, `25/40` Strict1050):** [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) (`f8f0f0aeffed32667433155ba3d5aac8e2ec111f`)
- **ACT Adaptive v2 EMA (`20/40` RW, `18/40` Strict1050):** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) (`5e8cebc8ce7eda30864365c9883958cfc01ec3af`)
- **X-VLA v5 12K PowerEMA (`24/40` RW, `24/40` Strict1050, `57.78 ms` `locked40` / `62.68 ms` `4-seed`, 2 passing videos):** [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) (`0dee555a42b4fc1a7f7507294572e6ea82b221de`) *(v5 16K EMA `21/40` RW, v4 8K `21/40` RW, and v4 3K `16/40` RW retained in `results/xvla_clean100_verified.json`)*

## Platform Status
- **Ubuntu Linux (RTX 5090 32 GB):** Verified baseline.
- **Native Windows 11 (RTX 4070 8 GB):** CPU tools, Eval Studio, Stage 1 handover physics (`5,185 MiB`), and bounded 8 GB ACT/SmolVLA training verified; Stage 2 full 3-camera rendering experimental (not yet qualified on 32 GB RAM). Measured `c74a2c3` probes (`PyAV`, `Clean100`, `7,168 MiB` cap intact): **ACT `B8×12=96`, 50 updates** `PASS` (`3,624 MiB` PyTorch res., `4,558 MiB` peak driver GPU, `13.79 GiB` min free RAM, `152.57 s`, `0.384 updates/s`); **SmolVLA `B8×2=16`, 50 updates** `PASS` (`5,137 MiB` peak driver GPU, `13.25 GiB` min free RAM, `65.99 s`, `1.16 steps/s` avg / `~2.1` steady-state); **offline `SmolVLMProcessor`** `PASS` (`num2words 0.5.14`). See [Windows 11 Laptop Qualification Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md).
- **WSL2:** CUDA-only (local `OVRTX` camera rendering not supported).

See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md), [Reproducibility](docs/REPRODUCIBILITY.md), [Assets & Licenses](docs/ASSETS_AND_LICENSES.md), and [Publication Checklist](PUBLICATION_CHECKLIST.md).
