# Current Status — Four Rigid Bimanual Tasks

> [← Back to README](README.md) · [Quickstart](docs/QUICKSTART.md) · [Tasks & Demo Workflow](docs/TASKS_AND_DEMO_WORKFLOW.md)

All results are **simulation only** on **Isaac Lab 3.1.0 + Newton 1.9.0** (`OVPhysX` physics + `OVRTX` path-traced cameras) with dual SO-101 arms. External robot USD geometry and pretrained base models are downloaded separately from their upstream providers.

| Task | Status | Notes |
|---|---|---|
| **`handover`** (`cube_handover_v1`) | **Flagship benchmark** | Clean cohorts + optional handover-only corrective cohorts, LeRobot v3 export, static/moving GUI, and `locked40` closed-loop evaluation across ACT, Diffusion, and Cosmos3-Edge. |
| **`stack`** (`cooperative_stack_bimanual_v1`) | **10-demo live GPU run: `5/10` accepted & exported** | Verified in `factory_verify10_20270101` (`seeds 992000, 992002, 992004, 992006, 992008`); Stage 1/2 certification, LeRobot v3 export, fresh training, and static camera inspection. |
| **`sorting`** (`multicolor_cube_sort_v1`) | **Stage-1 physics cert `0/10` on live rerun — under diagnosis** | `Green R->L` seed sampler fixed; live `factory_verify10_20270101_sorting_v2` rejected 10/10 (`5×` jaw `qd 1.5328 > 0.969 rad/s`, `4×` `max(abs(q - prev)) = 1.060° > 1.0°` boundary, `1×` seed `997302` physically succeeded all placements/guards but evaluator `cross_arm_handover_verified` remained `False`). |
| **`box`** (`handled_loaded_box_source_v1`) | **10-demo live GPU run: `6/10` accepted & exported** | Verified in `factory_verify10_20270101` (4 rejected by strict guards); per-tick rigid-body Cartesian IK keeps handle span error `<0.001 mm`. |

## Private Hugging Face Repositories

- **Clean100 dataset (100 normal handover demos, causal12):** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) (`06786443dbce1578ffe5caacc8704b81ed5ab524`)
- **Corrective80 dataset (80 handover recovery demos, separate):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) (`6ebb8e2451b012df1e29df91d0c45b520d1ec5f1`)
- **Assets pack (`portable_dual_assets` 75.41 MiB + `handled_box_source_bundle` 52.48 MiB):** [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) (`3998a4ca76cc18dca497e38c00291f0161b26ba3`)
- **Cosmos3-Edge R32 `36K` EMA adapter (`34/40` RW+retreat, `36/40` RW basket, `32/40` Strict1050, `29/40` Strict900):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (`41bd59b1ad306b6122f5ef4a3e2d54cd97b8ea7b`)
- **Diffusion H32 EMA (`28/40` RW, `28/40` Strict1050):** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) (`ea6894956cd18d71186b5e6b71122f15d98f0bb3`)
- **SmolVLA 32K EMA (`26/40` RW, `25/40` Strict1050):** [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) (`b36eda5913072dcc1be291f4a14693cb72bb9100`)
- **ACT Adaptive v2 EMA (`20/40` RW, `18/40` Strict1050):** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) (`ec05b0fe9cf01e495ecd79ccf9079069d1a356d3`)
- **X-VLA v5 12K PowerEMA (`24/40` RW, `24/40` Strict1050, `62.68 ms` 4-seed, 2 passing videos):** [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) (`1d3a7e13e16b7e7e3945a704018df0a02f06e181`) *(v5 16K EMA `21/40` RW, v4 8K `21/40` RW, and v4 3K `16/40` RW retained in `results/xvla_clean100_verified.json`)*

## Platform Status
- **Ubuntu Linux (RTX 5090 32 GB):** Verified baseline.
- **Native Windows 11 (RTX 4070 8 GB):** **HOLD — awaiting live laptop retest on latest commit** — live WDDM `C+G` Toolhelp32/`%SystemRoot%`/LUID-counter guard, watchdog FD race lock, Diffusion `last_checkpoint.txt` pointer, typed Win32 `HWND` proof, pinned HF asset bootstrap, and guarded `laptop_8gb` ACT/SmolVLA train CLIs landed ([Windows 11 Laptop Qualification Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md)).
- **WSL2:** CUDA-only (local `OVRTX` camera rendering not supported).

See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md), [Reproducibility](docs/REPRODUCIBILITY.md), [Assets & Licenses](docs/ASSETS_AND_LICENSES.md), and [Publication Checklist](PUBLICATION_CHECKLIST.md).
