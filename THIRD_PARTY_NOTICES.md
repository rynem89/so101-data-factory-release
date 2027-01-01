# Third-Party Notices and Attribution

This repository builds upon and interfaces with open-source and third-party robotics software and hardware assets. Original repository code does not grant redistribution rights to proprietary vendor binaries, shaders, or wheels.

## Bundled Third-Party Assets

- **SO-ARM101 Hex-Nut Wrist Camera Mount (`assets/camera_mount/SO-ARM101_camera_wrist_mount.stl`)**
  - Upstream: https://github.com/TheRobotStudio/SO-ARM100/tree/main/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module
  - License: Apache License 2.0 (see `assets/camera_mount/LICENSE`)
  - SHA-256: `e17a626158951ac8cdf8d960962c1a3c8bf23b64635a02f88b62016fe895cef8`

## Externally Hosted Assets (Excluded From Git for Size / Pending Public Sign-Off)

- **NVIDIA Isaac Sim 6.2 RobotStudio SO-101 Standard & Multiphysics SysID Camera USD (`portable_dual_assets`, 21 deps, `75.41 MiB` total)**
  - Listed as **Apache 2.0** in the [NVIDIA Isaac Sim 6.2 SO-101 catalog](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_manipulator.html#robotstudio).
  - Contain `17` `OmniPBR` **material prim/path references** resolved at runtime — **zero `.mdl` shader bytes** are redistributed.
  - Excluded from Git to stay under `< 1 MiB` per file. Verify locally or bootstrap via `scripts/prepare_portable_dual_assets.py --verify-bundle` / `--bootstrap-hf`; see [docs/ASSETS_AND_LICENSES.md](docs/ASSETS_AND_LICENSES.md) for full per-dependency provenance and [configs/asset_manifest.json](configs/asset_manifest.json).
- **External `box` Task Source Bundle (`SO101_BOX_SOURCE`)**
  - Derived from `AIRSEAI 5d69bbfb96677e5fd52b4fd60b5824c17de68ce6` (14 hash-pinned files kept outside Git). See [docs/HANDLED_BOX_SOURCE.md](docs/HANDLED_BOX_SOURCE.md).

## Software Dependencies (Installed Separately by User)

### Permissive Open-Source Packages
- **Isaac Lab (`isaaclab==3.1.0`)**: BSD-3-Clause — https://github.com/isaac-sim/IsaacLab
- **Newton (`newton==1.9.0`, `newton-usd-schemas==0.9.0`)**: Apache-2.0
- **Warp (`warp-lang==1.20.1`)**: Apache-2.0
- **OpenUSD / `usd-exchange==3.0.1`**: Apache-2.0 (modified)
- **LeRobot (`lerobot==0.7.1`)**: Apache-2.0 — https://github.com/huggingface/lerobot
- **Diffusers (`diffusers==0.39.0`)**, **Transformers**, **Accelerate**, **Safetensors**, **Datasets**: Apache-2.0
- **PyTorch / TorchVision**: BSD-3-Clause
- **NumPy / SciPy (incl. HiGHS MILP solver) / PyArrow / Pillow**: BSD-3-Clause / Apache-2.0 / MIT-CMU

### Proprietary NVIDIA Runtime Wheels (NOT Redistributed)
- **`ovphysx==0.8.1.45833638316`**: `LicenseRef-NVIDIA-Omniverse`
- **`ovrtx==0.7.0.1794596436`**: `LicenseRef-NvidiaProprietary`
- **`ovstage==0.4.0.1794520352`**: `LicenseRef-NvidiaProprietary`
- **`physx-usd-schemas==25.11.2.72696984`**: `LicenseRef-NVIDIA-Omniverse`
- **`warp-optix==0.3.3`**: `Apache-2.0 AND BSD-3-Clause AND LicenseRef-NVIDIA-OptiX AND LicenseRef-NVIDIA-RTX-SDK`

## Method Citations
- **ACT:** Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (arXiv:2304.13705).
- **Diffusion Policy:** Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (arXiv:2303.04137).
- **ScheduleGen:** Multi-arm MILP skill scheduling architecture inspired by Jawale et al. (arXiv:2610.39429); SO-101-specific implementation.
- **MimicGen / Isaac Lab Mimic:** Mandlekar et al. (CoRL 2023, arXiv:2310.17596); conceptual reference only (no upstream code bundled).
- **SkillGen / SkillMimicGen:** Garrett et al. (CoRL 2024, arXiv:2410.18907); conceptual reference only (no upstream code bundled).
- **Isaac Lab-Arena / Isaac Lab:** arXiv:2511.04831; conceptual reference only (runtime installed separately by user).
- **RoboTwin 1.0 / 2.0:** Chen et al. (arXiv:2409.02920, arXiv:2506.18088); conceptual reference only (no upstream code bundled).

## Native runtime performance disclosure

Native OVRTX/OVPhysX software benchmark timing and throughput are withheld from this release draft pending applicable permission; see [NVIDIA software license §8.9](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/) and [container benchmarking list](https://docs.nvidia.com/nvidia-containers-benchmarking.pdf). The retained machine-readable accuracy projections are not original timing receipts. Original records remain private.

## Root Repository License & Separate Rights Gates
The owner selected [Apache License 2.0](LICENSE) for original repository code, documentation and configuration files; third-party components retain their own license and attribution terms. This does not license external assets, vendor binaries, datasets, model checkpoints or user-supplied inputs, or authorize public release. Retain [docs/ASSETS_AND_LICENSES.md](docs/ASSETS_AND_LICENSES.md), [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md), [assets/camera_mount/LICENSE](assets/camera_mount/LICENSE), and [configs/asset_manifest.json](configs/asset_manifest.json), and complete owner rights review for:
- **NVIDIA Isaac Sim generated outputs & 6.2 RobotStudio/SysID inputs:** [NVIDIA output FAQ](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/license-faq.html#licensing-and-commercial-use) and [NVIDIA Isaac Sim Asset License](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-isaac-sim-asset.html) (derived USD/MDL bytes remain excluded).
- **TorchVision `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`) & derived fine-tuned ACT/Diffusion EMA weights (Option A owner-approved):** Original SO-101 contributions are **Apache-2.0** (`LICENSE`). TorchVision's complete **BSD-3-Clause** license & copyright (`TORCHVISION_LICENSE`, [pytorch/vision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE)) and verbatim pretrained-model disclaimer ([TorchVision pre-trained model terms](https://github.com/pytorch/vision#pre-trained-model-license)) are preserved in both HF model repos alongside [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [ImageNet access terms](https://www.image-net.org/download). Hugging Face's `timm` project ([`timm/resnet18.tv_in1k`](https://huggingface.co/timm/resnet18.tv_in1k), `timm/models/resnet.py`) labels `resnet18-f37072fd.pth` as `bsd-3-clause` (cited factually as ecosystem provenance, **not** direct written authorization from TorchVision), matching ecosystem precedent (`lerobot/act_aloha_sim_transfer_cube_human`, `armnet/busybox_push_green_button_diffusion_h16_ddim`). No standalone `resnet18-f37072fd.pth` or ImageNet images are redistributed, and clean-room `--backbone` / random-init training remains supported.

## SimScale measured-grasp correction attribution

The optional concurrent three-cube measured-grasp correction derives its right-side SE(3) relation from [ARISE-Initiative/SimScale](https://github.com/ARISE-Initiative/simscale/tree/5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52), commit `5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52`, upstream correction blob `3ebf76497233b716b8a8025cf7ca7b2150187b81`. The source license is MIT, copyright 2026 Tianyuan Dai; retain [the upstream license](docs/licenses/SimScale-MIT.txt), verified at upstream LICENSE blob `7e14d9458e1fb48d65b9354ebed7aa3b873359ef`. Local SO-101 event gating, calibrated 5-DoF replanning, guarded open-jaw retreat and certificate checks are task-specific adaptations. No SimScale source dataset, simulator assets, or pretrained models are bundled.
