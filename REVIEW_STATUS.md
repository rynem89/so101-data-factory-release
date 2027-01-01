# Current Status — Four Rigid Bimanual Tasks

> [← Back to README](README.md) · [Quickstart](docs/QUICKSTART.md) · [Tasks & Demo Workflow](docs/TASKS_AND_DEMO_WORKFLOW.md)

All results are **simulation only** on **Isaac Lab 3.1.0 + Newton 1.9.0** (`OVPhysX` physics + `OVRTX` path-traced cameras) with dual SO-101 arms. External robot USD geometry and pretrained base models are downloaded separately from their upstream providers.

| Task | Status | Notes |
|---|---|---|
| **`handover`** (`cube_handover_v1`) | **Verified end-to-end (flagship)** | Clean cohorts + optional handover-only corrective cohorts, LeRobot v3 export, static/moving GUI, and `locked40` closed-loop evaluation across ACT, Diffusion, and Cosmos3-Edge. |
| **`stack`** (`cooperative_stack_bimanual_v1`) | **10-demo live GPU run: `5/10` accepted & exported** | Verified in `factory_verify10_20270101` (`seeds 992000, 992002, 992004, 992006, 992008`); Stage 1/2 certification, LeRobot v3 export, fresh training, and static camera inspection. |
| **`sorting`** (`multicolor_cube_sort_v1`) | **`0/10` on live Stage-1 `v3` rerun — under diagnosis** | `Green R->L` seed sampler fixed; live `sorting` Stage-1 `v3` rerun rejected `10/10` (`5` FAR `source edge-contact IK failed strict geometry` + `5` NEAR `r_qd[5]=1.52..1.639 > 0.969 rad/s`, following prior `v2` `0/10`). |
| **`box`** (`handled_loaded_box_source_v1`) | **10-demo live GPU run: `6/10` accepted & exported** | Verified in `factory_verify10_20270101` (4 rejected by strict guards); per-tick rigid-body Cartesian IK keeps handle span error `<0.001 mm`. |

## Private Hugging Face Repositories

- **Clean100 dataset (100 normal handover demos, causal12):** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) (`684075c68070ffc3bcc90017530ca347a1f2eba2`)
- **Corrective80 dataset (80 handover recovery demos, separate):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) (`4dcc56cd3afa13bbae530bae8bfdeef1b73236a8`)
- **Assets pack (`portable_dual_assets` 75.41 MiB + `handled_box_source_bundle` 52.48 MiB):** [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) (`9c4c6cc3deed3986cb28858ca165901dcad7ca90`)
- **Cosmos3-Edge R32 `36K` EMA adapter (`34/40` RW+retreat, `36/40` RW basket, `32/40` Strict1050, `29/40` Strict900):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (`420e4146671a82db1d402c58d46c829b35a8fb63`)
- **Diffusion H32 EMA (`28/40` RW, `28/40` Strict1050):** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) (`6f29ace822e8029d1dcb0f80d2fc7752f4a998fb`)
- **SmolVLA 32K EMA (`26/40` RW, `25/40` Strict1050):** [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) (`3209b13356956ea6e74f363664aed2337db1a276`)
- **ACT Adaptive v2 EMA (`20/40` RW, `18/40` Strict1050):** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) (`152511908e684cc30f806465bdcbc8ffcd498dac`)
- **X-VLA v5 12K PowerEMA (`24/40` RW, `24/40` Strict1050, `62.68 ms` 4-seed, 2 passing videos):** [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) (`304d6e273d10249c47a8f150075951a9b49ee577`) *(v5 16K EMA `21/40` RW, v4 8K `21/40` RW, and v4 3K `16/40` RW retained in `results/xvla_clean100_verified.json`)*

## Platform Status
- **Ubuntu Linux (RTX 5090 32 GB):** Verified baseline.
- **Native Windows 11 (RTX 4070 8 GB):** CPU tools, Eval Studio, Stage 1 handover physics (`5,185 MiB`), and bounded 8 GB ACT/SmolVLA training verified; Stage 2 full 3-camera rendering experimental (not yet qualified on 32 GB RAM). Measured `c74a2c3` probes (`PyAV`, `Clean100`, `7,168 MiB` cap intact): **ACT `B8×12=96`, 50 updates** `PASS` (`3,624 MiB` PyTorch res., `4,558 MiB` peak driver GPU, `13.79 GiB` min free RAM, `152.57 s`, `0.384 updates/s`); **SmolVLA `B8×2=16`, 50 updates** `PASS` (`5,137 MiB` peak driver GPU, `13.25 GiB` min free RAM, `65.99 s`, `1.16 steps/s` avg / `~2.1` steady-state); **offline `SmolVLMProcessor`** `PASS` (`num2words 0.5.14`). See [Windows 11 Laptop Qualification Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md).
- **WSL2:** CUDA-only (local `OVRTX` camera rendering not supported).

See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md), [Reproducibility](docs/REPRODUCIBILITY.md), [Assets & Licenses](docs/ASSETS_AND_LICENSES.md), and [Publication Checklist](PUBLICATION_CHECKLIST.md).
