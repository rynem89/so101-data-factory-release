# Current Status — Four Rigid Bimanual Tasks

> [← Back to README](README.md) · [Quickstart](docs/QUICKSTART.md) · [Tasks & Demo Workflow](docs/TASKS_AND_DEMO_WORKFLOW.md)

All results are **simulation only** on **Isaac Lab 3.1.0 + Newton 1.9.0** (`OVPhysX` physics + `OVRTX` path-traced cameras) with dual SO-101 arms. External robot USD geometry and pretrained base models are downloaded separately from their upstream providers.

| Task | Status | Notes |
|---|---|---|
| **`handover`** (`cube_handover_v1`) | **Flagship benchmark** | Clean cohorts + optional handover-only corrective cohorts, LeRobot v3 export, static/moving GUI, and `locked40` closed-loop evaluation across ACT, Diffusion, and Cosmos3-Edge. |
| **`stack`** (`cooperative_stack_bimanual_v1`) | **CPU auto-bundle fixed; 10-demo live GPU rerun pending** | Multi-seed randomized planning, Stage 1/2 certification, LeRobot v3 export, fresh training, and static camera inspection. |
| **`sorting`** (`multicolor_cube_sort_v1`) | **CPU auto-bundle fixed; 10-demo live GPU rerun pending** | Multi-seed supported-table Green relay with dynamic retention checks, LeRobot v3 export, fresh training, and static camera inspection. |
| **`box`** (`handled_loaded_box_source_v1`) | **CPU FK box planner fixed; 10-demo live GPU rerun pending** | Per-tick rigid-body Cartesian IK keeps handle span error `<0.001 mm` across `seeds 0..20` (`<=0.0205 rad`); dual-arm lift of open box with 20 loose hex nuts. |

## Private Hugging Face Repositories

- **Clean100 dataset (100 normal handover demos, causal12):** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Corrective80 dataset (80 handover recovery demos, separate):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12)
- **Cosmos3-Edge R32 EMA adapter (`29/40` RW, `28/40` Strict1050):** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema)
- **Diffusion H32 EMA (`28/40` RW, `28/40` Strict1050):** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema)
- **SmolVLA 32K EMA (`26/40` RW, `25/40` Strict1050):** [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema)
- **ACT Adaptive v2 EMA (`20/40` RW, `18/40` Strict1050):** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema)
- **X-VLA v5 12K PowerEMA (`24/40` RW, `24/40` Strict1050, `57.78 ms`):** [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) *(v5 16K EMA `21/40` RW, v4 8K `21/40` RW, and v4 3K `16/40` RW retained in `results/xvla_clean100_verified.json`)*

## Platform Status
- **Ubuntu Linux (RTX 5090 32 GB):** Verified baseline.
- **Native Windows 11 (RTX 4070 8 GB):** **HOLD — awaiting post-P0 laptop retest** — P0 WDDM typed guard (`nvidia-smi -q -x` / NVML), watchdog FD race lock, Diffusion `last_checkpoint.txt` pointer, typed Win32 `HWND` proof, producer-pinned `--verify-bundle`, and guarded `laptop_8gb` ACT/SmolVLA train CLIs landed ([Windows 11 Laptop Qualification Guide](docs/WINDOWS11_LAPTOP_QUALIFICATION.md)).
- **WSL2:** CUDA-only (local `OVRTX` camera rendering not supported).

See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md), [Reproducibility](docs/REPRODUCIBILITY.md), [Assets & Licenses](docs/ASSETS_AND_LICENSES.md), and [Publication Checklist](PUBLICATION_CHECKLIST.md).
