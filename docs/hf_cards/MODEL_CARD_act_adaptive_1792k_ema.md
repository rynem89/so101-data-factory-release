---
license: other
license_name: apache-2.0-with-imagenet-resnet18-notice
license_link: https://huggingface.co/rynem8/so101-newton-act-clean100-ema/blob/main/LICENSE
library_name: lerobot
tags:
  - robotics
  - act
  - so101
  - bimanual
  - simulation
pipeline_tag: robotics
---

# ACT Adaptive v2 1.792M EMA — SO-101 Bimanual Handover (`clean100`, Staged Model Card)

> **Private Hugging Face model:** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema). Trained on [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12). Related models: [Cosmos3-Edge R32 EMA](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) · [Diffusion H32 EMA](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) · [Corrective80](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12).

- **Repo ID:** `rynem8/so101-newton-act-clean100-ema`
- **Domain:** **SIMULATION ONLY** (`m16_hybrid_legacy_overhead_v1`, Isaac Lab 3.1.0 + OVPhysX + OVRTX RTPT). Zero physical-robot transfer claimed.
- **Framework:** `lerobot==0.7.1`, `ACTPolicy` (`51,573,644` trainable params, shared ResNet-18 `IMAGENET1K_V1` + CVAE `latent=32`, `KL=10.0` + Transformer `d=512, h=8, ff=3200`, `n_obs_steps=1`, `chunk_size=30`, `exec_horizon=8`, `temporal_ensemble_coeff=null`).
- **Recipe & Exposure (`configs/act_adaptive_1792k_clean100.json`):** `bf16_fp32loss` (FP32 KL/L1 fixing legacy all-BF16 negative-KL bug; `min_kld_loss=4.214e-05`), `fast_equiv`, `torchcodec`, **`24×4=96` effective batch**, `sqrt` LR scaling (`lr_main=6.124e-5`, `lr_backbone=1.225e-5`), draw-indexed WSD (`32K / 1504K / 512K`, `min_lr_ratio=0.1`), EMA (`0.998500375`, `update_after_step=334`), **`1,792,000` counted draws / `18,667` updates** (`18,666×96 + 64`, `22.50` complete unpadded H30 window-equivalent passes over `79,627` starts), `6,030.75 s` (`100.51 min`) owner wall, `9,100 MiB` peak reserved (`12,104 MiB` peak total on `fast_b24_e96` capacity row) on single 32 GiB RTX 5090.
- **Offline inference bundle QA (CPU strict reload, zero rollout):** `6` payload files / `206,477,290` bytes, `lerobot==0.7.1`, `torch==2.15.0`, all saved normalizer/unnormalizer tensors byte-equal, empty cache / offline / sockets blocked, peak RSS `1,417,228 KiB`. Private EMA staging release manifest: `02bb861b8fb0754c3ece4994e0342180b7faecce66a5f17bc6a3192a616b4e66`.
- **12D conditioning & `clean100-causal12` reader check:** Strictly consumes ordered `3 × 480×480` RGB + `12D` `observation.state` → `12D` `action` (no 36D or `ENV` feature). Verified on the separate private `clean100-causal12` derivative (`ce7e63dcd7fe7e1c693fd52861bde2f8d2e31283a6e20fd30967c88a3628ba35`, reader receipt `5e7488c86bda6a04ecab1c0a153b9570992ed7d1d87b165704f50f047e4e8b9a`) with `12D` state and `30`-action window at indices `0`, `1`, `41755`, and `82526` (peak RSS `1,188,864 KiB`).
- **License & ResNet-18 backbone lineage (Option A owner-approved):** Original SO-101 contributions (configs, recipes, fine-tuned weights, processors, docs) are **Apache-2.0** (`LICENSE`). Fine-tuned from [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) (`ResNet18_Weights.IMAGENET1K_V1` / `resnet18-f37072fd.pth`), preserving TorchVision's complete **BSD-3-Clause** license & copyright (`TORCHVISION_LICENSE`, [pytorch/vision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE)). Hugging Face's `timm` project ([`timm/resnet18.tv_in1k`](https://huggingface.co/timm/resnet18.tv_in1k), `timm/models/resnet.py`) labels `resnet18-f37072fd.pth` as `bsd-3-clause` (cited factually as ecosystem provenance, **not** direct written authorization from TorchVision); ecosystem precedents include [`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) and [`armnet/busybox_push_green_button_diffusion_h16_ddim`](https://huggingface.co/armnet/busybox_push_green_button_diffusion_h16_ddim). Exact upstream TorchVision notice ([terms](https://github.com/pytorch/vision#pre-trained-model-license)): *"The pre-trained models provided in this library may have their own licenses or terms and conditions derived from the dataset used for training. It is your responsibility to determine whether you have permission to use the models for your use case."* Reloading reads `model.safetensors` directly without downloading `resnet18-f37072fd.pth`, and clean-room `--backbone` / random-init training remains supported.
- **Disjoint Selection:** Selected on disjoint **`dev8`** (`961100..961103` nom, `961000..961003` rand; `locked40_untouched_at_selection=true`), beating `1.536M EMA` (`0/8` vs `1/8` full, `2/8` pickup/lift/handover).

## Exact Immutable SHA-256 Pins

| Artifact | SHA-256 |
|---|---|
| EMA model weights (`model.safetensors`) | `559441ef364e737d657caa19436fdd7531ebc3605e2ed61b00c7072c2ef9d21c` |
| `locked40` eval receipt | `987e54a766df668a15667ffd6fa40773d8f562cfbe53f458fd30f509ec02480a` |
| `locked40` eval owner exit | `d1ead69ccaf685f7bd46c167a47c222f7ac2dfe9d5b79426c509346f934d3ffd` |
| `dev8` selection receipt | `853a0935dde7f5554ab256d2249c62973d7b51929f3b98a5547528021a75c913` |
| Checkpoint receipt | `d94c3a684ec4a89728e6e27eb939aa7188e491b74282541df6907a8fdef6e698` |
| Capacity matrix receipt (14 rows) | `be1202772f9b61037556918b81af97c0e500b4f04c2c9ff48cd6974d1228adc5` |
| `clean100` `dataset_manifest.json` | `2e7b59275c1c3d38de100942d33f8eb0b90dc3a41135aa4998eff1f06bdaadfc` |
| ResNet-18 `IMAGENET1K_V1` backbone | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |

## Verified Simulation Results (`locked40`, `5000..5019` nom + `5100..5119` rand)

**Strict vs relaxed (SIM):** strict1050 requires the full pickup→handover→clean basket placement→both-arms-home task (3 s each of verified lift/handover support), including 3 s resting-at-home dwell, within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. Strict900 uses the same criteria by 45 s. Relaxed **RW+retreat** allows the same task up to 82.5 s with logged slip (not an automatic failure) but still requires clean 0.5 s basket settle, 3 s simultaneous resting cube + both arms home, and all physical safeguards. RW Basket is a separate full basket pass without mandatory retreat. Same closed-loop rollout, strict frozen while RW can continue safely; no hardware claim.

| Metric | Passed / Total | Rate | Nominal / Random |
|---|---:|---:|---:|
| **`RW1650` Basket-Placement Success (Primary, SIM)** | **20/40** | **50.0%** | `8/20 / 12/20` |
| `RW1650+retreat` (Retreat-Inclusive, SIM) | `20/40` | `50.0%` | `8/20 / 12/20` |
| `strict1050` (Secondary, SIM) | **18/40** | **45.0%** | `7/20 / 11/20` |
| `strict900` (Crosscheck, SIM) | `17/40` | `42.5%` | `7/20 / 10/20` |

- **RW failure modes (`20/40`):** `12` `timeout` (`9/3`), `6` `torque_guard` (`2/4`), `1` `distractor_contact` (seed `5010`, `0` proven distractor closure), `1` `forbidden_contact:left/gripper:cube` (rand).
- **Strict failure modes (`22/40`):** `15` `timeout` (`10/5`), `4` `stable_grasp_slip` (`2/2`), `1` `distractor_contact` (`5010`), `1` `forbidden_contact:left/gripper:cube` (rand), `1` `torque_guard`.
- **Historical comparison preserved:** Legacy ACT 32K (`results/act_clean100_verified.json`, `256K` draws, `B=8`, all-BF16 negative-KL bug, dev4-selected) scored `0/40` and remains preserved unchanged as historical evidence. Diffusion 28K EMA (`28/40`) shares `1.792M` draws on `clean100` but differs in parameter count (`293.05M` vs `51.57M`), `n_obs_steps` (`2` vs `1`), and selection cohort (reused40 vs disjoint `dev8`).
- **Eval owner:** verified process cleanup and release; simulation telemetry remains private.
