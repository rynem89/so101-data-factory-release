# Asset Inventory, Per-Dependency Provenance & Licensing

> [← Back to README](../README.md) · [Third-Party Notices](../THIRD_PARTY_NOTICES.md) · [Environment](ENVIRONMENT.md) · [Quickstart](QUICKSTART.md)

## Executive Summary

**Important distinction — USD references vs. redistributed shaders vs. proprietary runtimes:**
1. **NVIDIA Isaac Sim 6.2 RobotStudio SO-101 & SysID USD inputs** are identified in the [Isaac Sim 6.2 SO-101 catalog](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_manipulator.html#robotstudio) as **Apache 2.0**.
2. The `OmniPBR` strings inside those USD/USDA files (`17` occurrences total across `3` files) are **material prim/path references** resolved at runtime — **zero `.mdl` shader bytes** are redistributed or inside `portable_dual_assets`.
3. The **21-file `portable_dual_assets` bundle (`75.41 MiB` / `79.07 MB` decimal)** is excluded from Git to honor our `< 1 MiB` repository file-size cap — **not** because all 21 files are proprietary. Users can verify or bootstrap it cleanly via `scripts/prepare_portable_dual_assets.py --verify-bundle` / `--bootstrap-hf` with producer-pinned SHA-256 verification.
4. **Genuinely proprietary components (never redistributed):** NVIDIA runtime Python wheels (`ovphysx`, `ovrtx`, `ovstage`, `physx-usd-schemas`, `warp-optix`), installed directly by users under NVIDIA license terms.

## Bundled in Git (`assets/`)

| Asset | Bytes | SHA-256 (prefix) | License / Origin |
|---|---:|---|---|
| `assets/hex_prism.usda` | 1,781 | `3487c8d3bd083116...` | Procedural `UsdPreviewSurface` Distractor_3 mesh (0 OmniPBR refs). Original project asset (**Apache 2.0**). |
| `assets/camera_mount/SO-ARM101_camera_wrist_mount.stl` | 173,884 | `e17a626158951ac8...` | **Apache 2.0** (`TheRobotStudio/SO-ARM100`, license included in `assets/camera_mount/LICENSE`). Visual reference only. |
| `assets/media/**` (PNG, GIF, SVG) | compact (`< 1 MiB` each) | tracked in Git | Project-rendered simulation media and original architecture diagrams. |

## Per-Dependency Provenance — All 21 `portable_dual_assets` Files + Cooked USD (`75.41 MiB` Total)

Producer-pinned `camera_equipped/portable_manifest.json` SHA-256: **`046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69`**

| Group / Path (relative to `SO101_ASSET_ROOT`) | Files | Bytes | OmniPBR *Prim Refs* | `.mdl` Bytes | Origin & License |
|---|---:|---:|---:|---:|---|
| **`standard/so101_new_calib.usd`** | 1 | 1,464 | 0 | 0 | NVIDIA Isaac Sim 6.2 RobotStudio SO-101 (**Apache 2.0**) |
| **`standard/configuration/so101_new_calib_base.usd`** | 1 | 23,239,477 | 1 | 0 | NVIDIA Isaac Sim 6.2 RobotStudio SO-101 (**Apache 2.0**) |
| **`standard/configuration/so101_new_calib_physics.usd`** | 1 | 5,259 | 0 | 0 | NVIDIA Isaac Sim 6.2 RobotStudio SO-101 (**Apache 2.0**) |
| **`standard/configuration/so101_new_calib_robot.usd`** | 1 | 1,611 | 0 | 0 | NVIDIA Isaac Sim 6.2 RobotStudio SO-101 (**Apache 2.0**) |
| **`sysid_camera/so101_new_calib.usda`** | 1 | 8,787 | 0 | 0 | NVIDIA Isaac Sim 6.2 Multiphysics SysID SO-101 (**Apache 2.0**) |
| **`sysid_camera/payloads/{base,robot,instances,materials,geometries}.*`** | 5 | 23,352,465 | 6 (`materials.usda`) | 0 | NVIDIA Isaac Sim 6.2 Multiphysics SysID SO-101 (**Apache 2.0**) |
| **`sysid_camera/payloads/{Physics/physics,Physics/physx,Robot/robot,Sensor/sensors}.usda`** | 4 | 18,710 | 0 | 0 | NVIDIA Isaac Sim 6.2 Multiphysics SysID SO-101 (**Apache 2.0**) |
| **`sysid_camera/payloads/so101-camera_mount/**`** (`SO-101_camera_mount.usda` + `payloads/{base,geometries,instances,materials}.*`) | 5 | 4,569,463 | 10 (`materials.usda`) | 0 | NVIDIA Isaac Sim 6.2 Multiphysics SysID SO-101 (**Apache 2.0**) |
| **`camera_equipped/robotstudio_camera.usda`** | 1 | 5,436 | 0 | 0 | **Project-owned** relative-path wrapper (**Apache 2.0**) |
| **`camera_equipped/robotstudio_camera_source.usda`** | 1 | 273 | 0 | 0 | **Project-owned** relative-path wrapper (**Apache 2.0**) |
| **`camera_equipped/portable_manifest.json`** | *(meta)* | 3,006 | 0 | 0 | **Project-owned** SHA-256 contract manifest (**Apache 2.0**) |
| **`source_physx_native_hulls_GEOMETRY_ONLY.usd`** | *(phys)* | 27,855,688 | 0 *(24 refs cited in legacy manifest only)* | 0 | **Project-derived** dual-arm cooked hull USD (197 PhysX convex hulls/arm; SHA-256 `0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9`). Excluded from Git for `< 1 MiB` size cap. |

*Total across all 21 analytical dependencies + cooked physical USD + manifest + receipt (`7,608` bytes): `79,068,887` bytes (`75.41 MiB` binary / `79.07 MB` decimal).*

## Upstream Sources & Zero-Legacy-Kit Bootstrap

Upstream NVIDIA Isaac Sim 6.2 RobotStudio sources (Apache 2.0 catalog entries):
1. `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots/RobotStudio/so101_new_calib/so101_new_calib.usd`
2. `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots_Multiphysics/RobotStudio/so101_new_calib_SysID/so101_new_calib.usda`

### Option A — Verify an Existing Local Bundle (Recommended, Zero Legacy Kit Needed)
```bash
python3 scripts/prepare_portable_dual_assets.py --verify-bundle "$SO101_ASSET_ROOT"
# Equivalent alias:
python3 scripts/prepare_robot_assets.py --verify-bundle "$SO101_ASSET_ROOT"
```

### Option B — Opt-In Verified Asset Pack Bootstrap (Pinned Public HF Repo)
No automatic download ever occurs. `--bootstrap-hf` downloads `portable_dual_assets/` from the pinned public Hugging Face asset pack **`rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff`** into a fresh directory and immediately verifies all 21 dependencies against the producer-pinned digest (`046c19d7...`):
```bash
python3 scripts/prepare_portable_dual_assets.py \
  --bootstrap-hf rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff \
  --out-dir "$SO101_ASSET_ROOT"
# Optional `box` task source bundle (52.48 MiB, 15 files):
python3 scripts/prepare_portable_dual_assets.py \
  --bootstrap-box-source rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff \
  --out-dir "$SO101_BOX_SOURCE"
```

### Option C — Rebuild Locally From Raw Upstream Inputs (Stages A–D)
1. **Stage A (CPU, included):** `scripts/prepare_robot_assets.py --compose-camera --standard-usd <std.usd> --sysid-usd <sysid.usda> --output assets/local/robotstudio_camera.usda`
2. **Stage B (External legacy Isaac Sim 6.2 Kit prerequisite):** Only needed if you do **not** have the pre-cooked `source_physx_native_hulls_GEOMETRY_ONLY.usd`. Run `scripts/readback_physx_hulls_kit.py` inside legacy Isaac Sim 6.2 Kit to capture 197 native cooked hulls.
3. **Stage C (CPU, included):** `scripts/prepare_robot_assets.py --bake-hulls --base-usd assets/local/robotstudio_camera.usda --hulls-manifest <manifest.json> --output assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd`
4. **Stage D (CPU, included):**
   `scripts/prepare_portable_dual_assets.py --licensed-source-root <licensed_source_root> --physical-usd assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd --out-dir <portable_dual_assets_dir> --prepare`
   (Omit `--prepare` for a no-write preview.)

## External `box` Task Source Bundle (`SO101_BOX_SOURCE`)

The `box` task (`handled_loaded_box_source_v1`) adapts the open handled-box transfer reference (`AIRSEAI 5d69bbfb96677e5fd52b4fd60b5824c17de68ce6`). Its external bundle (`Box.usda`, `Nut.usda`, `Shelf.usda`, `asset_manifest.json`, `reset.json`, `plan.npz`, and prior verification receipts — **14 hash-pinned files**, zero bytes committed in Git) must be staged locally via `scripts/prepare_handled_box_source.py` and supplied via `--box-source` or `SO101_BOX_SOURCE` (see [Handled Box Source](HANDLED_BOX_SOURCE.md)). The other three tasks (`handover`, `stack`, `sorting`) require **only** `SO101_ASSET_ROOT` (using procedural geometry + bundled `assets/hex_prism.usda`).

## Hosted on Hugging Face (Public & Ungated — No Token Required)

Datasets and trained checkpoints are **not missing** — they are publicly hosted on **Hugging Face** (ungated, no token required) to keep Git small:
- `Clean100` dataset: [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- `Corrective80` dataset: [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12)
- `Assets Pack` (`portable_dual_assets` + `handled_box_source_bundle`): [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets)
- `Cosmos3-Edge R32 EMA`: [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema)
- `Diffusion H32 EMA`: [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema)
- `SmolVLA 32K EMA`: [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema)
- `X-VLA v5 12K PowerEMA`: [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema)
- `ACT Adaptive v2 EMA`: [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema)

## Licensing & Third-Party Rights Decisions

1. **Original code, configs & docs:** [Apache 2.0](../LICENSE) (already selected; does **not** grant third-party weight or shader rights).
2. **Pretrained `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`) & derived ACT/Diffusion EMA weights (Option A owner-approved):** Original SO-101 contributions (configs, recipes, fine-tuned weights/adapters, processors, docs) are **Apache-2.0** (`LICENSE`). TorchVision's complete **BSD-3-Clause** license, copyright notice, and attribution are preserved verbatim (`TORCHVISION_LICENSE`, [pytorch/vision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE)). Hugging Face's `timm` project ([`timm/resnet18.tv_in1k`](https://huggingface.co/timm/resnet18.tv_in1k), `timm/models/resnet.py`) labels the exact `resnet18-f37072fd.pth` weight URL as `bsd-3-clause` — cited factually as ecosystem provenance evidence, **not** direct written authorization from TorchVision. Public ecosystem precedent includes [`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) and [`armnet/busybox_push_green_button_diffusion_h16_ddim`](https://huggingface.co/armnet/busybox_push_green_button_diffusion_h16_ddim). TorchVision's verbatim pre-trained model disclaimer is retained: *"The pre-trained models provided in this library may have their own licenses or terms and conditions derived from the dataset used for training. It is your responsibility to determine whether you have permission to use the models for your use case."* ([TorchVision pre-trained terms](https://github.com/pytorch/vision#pre-trained-model-license)). No standalone `resnet18-f37072fd.pth` or ImageNet images are redistributed; reloading reads `model.safetensors` directly without downloading `resnet18-f37072fd.pth`, and clean-room `--backbone` / random-init training remains supported.
3. **NVIDIA Isaac Sim generated simulation outputs & §8.9 runtime benchmarking:** Reviewed against [Isaac Sim FAQ](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/license-faq.html#licensing-and-commercial-use), [Isaac Sim Asset License](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-isaac-sim-asset.html), and [NVIDIA enterprise SLA §8.9](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/). Both `ovphysx` and `ovrtx` wheels include NVIDIA Enterprise SLA §8.9 restrictions; native simulator FPS/throughput/stage-timing benchmarks remain excluded from this repository.
4. **AIRSEAI-derived `box` source bundle (`SO101_BOX_SOURCE`):** Upstream `AIRSEAI/AIRSEAI-2.0` (`5d69bbfb96677e5fd52b4fd60b5824c17de68ce6`) is **Apache License 2.0** (not MIT; SimScale MIT applies only to the optional `stack` measured-grasp correction). Attribution is included inside `handled_box_source_bundle/LICENSE_AND_PROVENANCE.md` in the public HF asset pack (`rynem8/so101-newton-assets`).
5. **External `portable_dual_assets` pack hosting:** The `75.41 MiB` Apache-2.0-derived bundle (and `52.48 MiB` `handled_box_source_bundle`) is publicly hosted (ungated, no token required) at [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) with full RobotStudio/NVIDIA attribution notices.
