# Current Status — Four Rigid Bimanual Tasks

> [← Back to README](README.md) · [Quickstart](docs/QUICKSTART.md) · [Tasks & Demo Workflow](docs/TASKS_AND_DEMO_WORKFLOW.md)

All results are **simulation only** on **Isaac Lab 3.1.0 + Newton 1.9.0** (`OVPhysX` physics + `OVRTX` path-traced cameras) with dual SO-101 arms. External robot USD geometry and pretrained base models are downloaded separately from their upstream providers.

| Task | Status | Notes |
|---|---|---|
| **`handover`** (`cube_handover_v1`) | **Verified end-to-end (flagship)** | Clean cohorts + optional handover-only corrective cohorts, LeRobot v3 export, static/moving GUI, and `locked40` closed-loop evaluation across ACT, Diffusion, and Cosmos3-Edge. |
| **`stack`** (`cooperative_stack_bimanual_v1`) | **10-demo live GPU run: `5/10` accepted & exported (`6,651` frames)** | Verified in `factory_verify10_20270101` (`seeds 992000, 992002, 992004, 992006, 992008`); Stage 1/2 certification, LeRobot v3 export, fresh training, and static camera inspection. |
| **`sorting`** (`multicolor_cube_sort_v1`) | **10-demo live GPU run: `6/10` certified & exported (`11,863` frames)** | Stage-1 receipt SHA `9943207fe3f65e5df87051ffe860bce7ffa6a06d3f8137fc2a28ad29d8e2266d`, Stage-2 dataset manifest SHA `47c4f5f628d8cba16db4ffb5d6e858abd4f58674742c08100d8c3222739217f2`, peak VRAM `12,013 MiB`, `35.95 GiB` min free RAM; zero guard weakening. |
| **`box`** (`handled_loaded_box_source_v1`) | **10-demo live GPU run: `6/10` accepted & exported (`5,058` frames)** | Verified in `factory_verify10_20270101` (4 rejected by strict guards); per-tick rigid-body Cartesian IK keeps handle span error `<0.001 mm`. |

## Public Hugging Face Repositories (Ungated, `v1.0.0`)

- **Clean100 dataset (100 normal handover demos, causal12):** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) (`3dd367db54dbfd97de2ce7c2f6214a9fff0a298b`)
- **Corrective80 dataset (80 handover recovery demos, separate):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) (`2e6ba4ae8d44a7878d297b7d69aa91a9292fd425`)
- **Assets pack (`portable_dual_assets` 75.41 MiB + `handled_box_source_bundle` 52.48 MiB):** [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) (`1fb06e073937dbce5c363fd9750130aac0e85bff`)
- **Cosmos3-Edge R32 `36K` EMA adapter (`34/40` RW+retreat, `36/40` RW basket, `32/40` Strict1050, `29/40` Strict900):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (`96d1f6c753e41eb2fbfa1b2204abdc9aad2464c6`)
- **Diffusion H32 EMA (`28/40` RW, `28/40` Strict1050):** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) (`fe793686aeabf5c8b6c6585cc23d527a4f1a3ee3`)
- **SmolVLA 32K EMA (`26/40` RW, `25/40` Strict1050):** [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) (`9dd85f8412b71f3e36a595dd68b12acdb4c2d225`)
- **ACT Adaptive v2 EMA (`20/40` RW, `18/40` Strict1050):** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) (`9efa82b6344cf622cb3da33af7153cd8a3237669`)
- **X-VLA v5 12K PowerEMA (`24/40` RW, `24/40` Strict1050, `62.68 ms` 4-seed, 2 passing videos):** [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) (`b22d48d3a917db8756ec0921453e755e222c0bb3`) *(v5 16K EMA `21/40` RW, v4 8K `21/40` RW, and v4 3K `16/40` RW retained in `results/xvla_clean100_verified.json`)*

## Platform Status
- **Ubuntu Linux (RTX 5090 32 GB):** Verified baseline.
- **Native Windows 11 (RTX 4070 8 GB):** CPU tools, Eval Studio, Stage 1 handover physics (`5,185 MiB`), and bounded 8 GB ACT/SmolVLA training verified; Stage 2 full 3-camera rendering experimental (not yet qualified on 32 GB RAM). Measured `c74a2c3` probes (`PyAV`, `Clean100`, `7,168 MiB` cap intact): **ACT `B8×12=96`, 50 updates** `PASS` (`3,624 MiB` PyTorch res., `4,558 MiB` peak driver GPU, `13.79 GiB` min free RAM, `152.57 s`, `0.384 updates/s`); **SmolVLA `B8×2=16`, 50 updates** `PASS` (`5,137 MiB` peak driver GPU, `13.25 GiB` min free RAM, `65.99 s`, `1.16 steps/s` avg / `~2.1` steady-state); **offline `SmolVLMProcessor`** `PASS` (`num2words 0.5.14`). See [Windows 11 Laptop Qualification Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md).
- **WSL2:** CUDA-only (local `OVRTX` camera rendering not supported).

See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md), [Reproducibility](docs/REPRODUCIBILITY.md), [Assets & Licenses](docs/ASSETS_AND_LICENSES.md), and [Publication Checklist](PUBLICATION_CHECKLIST.md).
