---
license: other
license_name: apache-2.0-with-imagenet-resnet18-notice
license_link: https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema/blob/main/LICENSE
library_name: lerobot
tags:
  - robotics
  - diffusion-policy
  - so101
  - bimanual
  - simulation
pipeline_tag: robotics
---

# Diffusion Policy 28K EMA — SO-101 Bimanual Handover (`clean100`, Staged Model Card)

> **Private Hugging Face model:** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema). Trained on [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12). Related models: [Cosmos3-Edge R32 EMA](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) · [ACT Adaptive v2 EMA](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) · [Corrective80](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12).

- **Repo ID:** `rynem8/so101-newton-diffusion-clean100-ema`
- **Domain:** **SIMULATION ONLY** (`m16_hybrid_legacy_overhead_v1`, Isaac Lab 3.1.0 + OVPhysX + OVRTX RTPT). Zero physical-robot transfer claimed.
- **Framework:** `lerobot==0.7.1`, `DiffusionPolicy` (`293,052,524` trainable params, 3× separate ResNet-18 `IMAGENET1K_V1` + `SpatialSoftmax(32)` + 1D UNet `[512, 1024, 2048]`, DDIM `100 → 10`, `n_obs_steps=2`, `horizon=32`, `exec_horizon=8`).
- **Training exposure:** `B=64`, `bf16`, `seed=1000`, `28,000` updates = **`1,792,000` eligible anchors** (`~21.90` passes over `81,827` anchors, `drop_n_last_frames=7`), `~5,640 s` (~1 h 34 min) cumulative wall, `18,050 MiB` peak total VRAM on single 32 GiB RTX 5090.
- **Offline inference bundle QA (CPU strict reload, zero rollout):** `6` payload files / `1,172,412,934` bytes, `lerobot==0.7.1`, `torch==2.15.0`, all saved normalizer/unnormalizer tensors byte-equal, empty cache / offline / sockets blocked, peak RSS `3,313,592 KiB`. Private EMA staging release manifest: `02bb861b8fb0754c3ece4994e0342180b7faecce66a5f17bc6a3192a616b4e66`.
- **12D conditioning & `clean100-causal12` reader check:** Saved config metadata retained read-only; removing `observation.state_deployable_36d` in memory produced bit-identical normalized state/action/camera tensors (`2×12D` obs, `32`-action window) and identical native conditioning output even with an injected auxiliary tensor (stub image encoders; no checkpoint forward) at indices `0`, `1`, `41755`, and `82526` (peak RSS `1,256,060 KiB`, reader receipt `5e7488c86bda6a04ecab1c0a153b9570992ed7d1d87b165704f50f047e4e8b9a`).
- **License & ResNet-18 backbone lineage (Option A owner-approved):** Original SO-101 contributions (configs, recipes, fine-tuned weights, processors, docs) are **Apache-2.0** (`LICENSE`). Fine-tuned from [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) (`ResNet18_Weights.IMAGENET1K_V1` / `resnet18-f37072fd.pth`), preserving TorchVision's complete **BSD-3-Clause** license & copyright (`TORCHVISION_LICENSE`, [pytorch/vision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE)). Hugging Face's `timm` project ([`timm/resnet18.tv_in1k`](https://huggingface.co/timm/resnet18.tv_in1k), `timm/models/resnet.py`) labels `resnet18-f37072fd.pth` as `bsd-3-clause` (cited factually as ecosystem provenance, **not** direct written authorization from TorchVision); ecosystem precedents include [`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) and [`armnet/busybox_push_green_button_diffusion_h16_ddim`](https://huggingface.co/armnet/busybox_push_green_button_diffusion_h16_ddim). Exact upstream TorchVision notice ([terms](https://github.com/pytorch/vision#pre-trained-model-license)): *"The pre-trained models provided in this library may have their own licenses or terms and conditions derived from the dataset used for training. It is your responsibility to determine whether you have permission to use the models for your use case."* Reloading reads `model.safetensors` directly without downloading `resnet18-f37072fd.pth`, and clean-room `--backbone` / random-init training remains supported.

## Exact Immutable SHA-256 Pins

| Artifact | SHA-256 |
|---|---|
| EMA model weights (`model.safetensors`) | `bdd5f5b41679a3a8e9077b39a1a8606767febe9639803a3716e2009465c98a3b` |
| `locked40` eval summary receipt | `825f96b8c99d2b4f23d41a3a2c633f28a803992aba41bf779577404d2fa213b5` |
| `clean100` `dataset_manifest.json` | `2e7b59275c1c3d38de100942d33f8eb0b90dc3a41135aa4998eff1f06bdaadfc` |
| ResNet-18 `IMAGENET1K_V1` backbone | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |

## Verified Simulation Results (`locked40`, `5000..5019` nom + `5100..5119` rand)

**Strict vs relaxed (SIM):** strict1050 requires the full pickup→handover→clean basket placement→both-arms-home task (3 s each of verified lift/handover support), including 3 s resting-at-home dwell, within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. Strict900 uses the same criteria by 45 s. Relaxed **RW+retreat** allows the same task up to 82.5 s with logged slip (not an automatic failure) but still requires clean 0.5 s basket settle, 3 s simultaneous resting cube + both arms home, and all physical safeguards. RW Basket is a separate full basket pass without mandatory retreat. Same closed-loop rollout, strict frozen while RW can continue safely; no hardware claim.

| Metric | Passed / Total | Rate | Nominal / Random |
|---|---:|---:|---:|
| **`RW1650` Basket-Placement Success (Primary, SIM)** | **28/40** | **70.0%** | `17/20 / 11/20` |
| `RW1650+retreat` (Retreat-Inclusive, SIM) | `28/40` | `70.0%` | `17/20 / 11/20` |
| `strict1050` (Secondary, SIM) | **28/40** | **70.0%** | `17/20 / 11/20` |
| `strict900` (Crosscheck, SIM) | `25/40` | `62.5%` | `15/20 / 10/20` |

- **Strict failure modes (`12/40`):** `7` `stable_grasp_slip`, `2` `torque_guard` (`5102`, `5117`), `1` `carried_object_env_contact` (`5111`), `2` `timeout` (`5104`, `5113`), `0` distractor contacts.
- **Eval seed:** `flow_seed=0` (`blake2b`); simulation telemetry remains private.
- **Caveat:** Selected on **reused `locked40`** across Diffusion checkpoints (12.5K/16K/28K/32K), **not** an untouched blind holdout. `final_unseen_holdout` (`9000..9099`, `9100..9199`) remains locked.
- **Intended use / exclusions:** Simulation research benchmark only; no physical-robot safety qualification, no proprietary NVIDIA assets bundled, and DAgger recovery remains parked/unverified.
