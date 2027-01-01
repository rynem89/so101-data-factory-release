# Asset Inventory, Provenance & Licensing

## Redistribution Summary

The [NVIDIA Isaac Sim 6.2 SO-101 catalog](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_manipulator.html#robotstudio) identifies the RobotStudio standard and Multiphysics entries as Apache 2.0. Raw derived USD/MDL remain excluded. The [NVIDIA enterprise software agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/) §8.9 restricts public benchmark publication; the [approved container benchmarking list](https://docs.nvidia.com/nvidia-containers-benchmarking.pdf) does not establish permission for the OVRTX/OVPhysX stack. Native runtime performance telemetry stays private, pending explicit applicable clearance. Own model training recipes and task-success aggregates are distinct.

| Asset / Artifact | Bundled in Git? | Bytes | SHA-256 (prefix) | License / Risk |
|---|:---:|---:|---|---|
| `assets/hex_prism.usda` | **YES** | 1,781 | `3487c8d3bd083116...` | Procedural `UsdPreviewSurface` Distractor_3 mesh; **0** external/MDL refs. Safe to redistribute. |
| `assets/camera_mount/SO-ARM101_camera_wrist_mount.stl` | **YES** | 173,884 | `e17a626158951ac8...` | **Apache-2.0** (`TheRobotStudio/SO-ARM100`, license included in `assets/camera_mount/LICENSE`). Reference mesh only; not instantiated in physics. |
| `source_physx_native_hulls_GEOMETRY_ONLY.usd` (active robot USD, 197 cooked PhysX hulls/arm) | **NO** | 27,855,688 | `0750e2d969d0515b...` | **EXCLUDED (HIGH RISK).** Derived from NVIDIA Isaac Sim 6.2 S3 USD packs; contains **24** `@OmniPBR.mdl@` refs. Governed by NVIDIA Omniverse / Isaac Sim Asset License. |
| Other derived robot `.usd` variants (`so101_camera_newton_ready.usd`, `APPROX_ONLY`, `MEASURED_MATERIALS*`) | **NO** | ~27.8 MB each | — | **EXCLUDED (HIGH RISK).** Derived from NVIDIA Isaac Sim 6.2 S3 USD packs; 24–38 `@OmniPBR.mdl@` refs each. |
| Raw `clean100` dataset (300 MP4s + Parquet) | **NO** | — | 306-file manifest | **EXCLUDED.** Regeneration recipe via two-stage factory from `manifests/clean100_manifest.json` + SHA-256 manifest. |
| Model checkpoints (`*.safetensors`, `*.pt`, `*.pth`) | **NO** | — | receipt SHAs | **EXCLUDED.** Train using `scripts/train_diffusion.py` / `scripts/train_act.py`; exact historical checkpoint bytes are not bundled. |
| Proprietary NVIDIA Python wheels (`ovphysx`, `ovrtx`, `ovstage`, `physx-usd-schemas`, `warp-optix`) | **NO** | — | pinned in `configs/requirements-sim.txt` | Installed directly by the user under NVIDIA's respective license terms. |

## Upstream Provenance of the External Robot USD
The external production robot USD (`assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd`) derives from:
1. **NVIDIA Isaac Sim 6.2 Standard SO-101 USD:**
   `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots/RobotStudio/so101_new_calib/so101_new_calib.usd`
2. **NVIDIA Isaac Sim 6.2 Multiphysics SysID Camera SO-101 USD:**
   `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots_Multiphysics/RobotStudio/so101_new_calib_SysID/so101_new_calib.usda`

## 3-Stage Robot USD Derivation Chain (NOT Fully Self-Contained)

This repository provides CPU-only OpenUSD derivation code in `src/bimanual_so101/sim/robot_usd_builder.py` (exposed via `scripts/prepare_robot_assets.py`), **NOT** the proprietary NVIDIA USD inputs or legacy Kit runtime:

1. **Stage A — Camera Composition (CPU, implemented here):**
   `scripts/prepare_robot_assets.py --compose-camera --standard-usd <std.usd> --sysid-usd <sysid.usda> --output assets/local/robotstudio_camera.usda`
   Merges standard physics with the SysID wrist camera housing and pinhole leaf (`gripper/wowrobo_2MP_camera/pinhole`), asserting exact prim-level `physics_signature` invariance.
2. **Stage B — Native PhysX Hull Cooking Readback (EXTERNAL prerequisite):**
   Capturing the 197 native cooked convex hulls requires legacy **Isaac Sim 6.2 Kit** (`omni.physx.get_physx_cooking_interface().request_convex_collision_representation(..., run_asynchronously=False)`). Kit-less Isaac Lab 3.1 `ovphysx` does **not** expose this API, so users must either run that readback externally or supply an already-qualified `source_physx_native_hulls_GEOMETRY_ONLY.usd`.
   Portable Stage B helper: `scripts/readback_physx_hulls_kit.py` inside an already initialized, paused Isaac Sim 6.2 Kit scene, using the exact native callback and mesh-local checks. Historical 17-collider geometry basis was replay-validated on CPU; portable Kit execution itself remains untested. See [BUILD_YOUR_OWN.md](BUILD_YOUR_OWN.md).
3. **Stage C — Hull Validation & Bake (CPU, implemented here):**
   `scripts/prepare_robot_assets.py --bake-hulls --base-usd assets/local/robotstudio_camera.usda --hulls-manifest <manifest.json> --output assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd`
   Validates closed 2-manifold edges, outward polygon normals, and per-collider SHA-256 digests, bakes `physics:approximation="convexHull"`, and writes `<output>.audit.json` exclusively.
4. **Stage D — Portable Bundle Assembly (CPU, implemented here):**
   `scripts/prepare_portable_dual_assets.py --licensed-source-root <licensed_source_root> --physical-usd assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd --out-dir <portable_dual_assets_dir> --prepare`
   (Omit `--prepare` for a no-write preview.) Normalizes relative USD paths and emits `camera_equipped/portable_manifest.json` with SHA-256 digests so `SO101_ASSET_ROOT` can be copied cleanly across Ubuntu and Windows 11 machines without bundling proprietary NVIDIA assets in Git. Verify all 21 bundle dependencies against the producer-pinned manifest digest with:
   `scripts/prepare_portable_dual_assets.py --verify-bundle <portable_dual_assets_dir>` (or `scripts/prepare_robot_assets.py --verify-bundle <portable_dual_assets_dir>`).

Expected files inside `SO101_ASSET_ROOT`:
- `source_physx_native_hulls_GEOMETRY_ONLY.usd` (`27,855,688` bytes, SHA-256 `0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9`)
- `camera_equipped/robotstudio_camera.usda`
- `camera_equipped/portable_manifest.json`

Verify your local qualified USD with:
```bash
python3 scripts/prepare_robot_assets.py --verify-only
```

## Reproduction boundaries
The code, recipe, seed lists and hash manifests support local verification and regeneration, not a claim that independent renderer contexts generate bitwise-identical RGB or that regenerating the data will reproduce the historical dataset/checkpoint hashes. The exact historical SHA-pinned dataset/checkpoint evidence and qualified licensed robot USD must be supplied locally for official exact selection/evaluation. The staged portable selection manifest contains relative receipt paths only; actual original receipts and weights stay external.

## Missing Permission / Pre-Publication Notice
- **Root Repository License:** The owner selected [Apache 2.0](../LICENSE) for original code, documentation and configuration files. Separate asset-specific rights, notices, dataset/model rights and public-release approval are not granted by this selection. Cross-reference [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), [PUBLICATION_CHECKLIST.md](../PUBLICATION_CHECKLIST.md), [assets/camera_mount/LICENSE](../assets/camera_mount/LICENSE), and [configs/asset_manifest.json](../configs/asset_manifest.json).
- **NVIDIA Generated Simulation Output Rights (HOLD Pending Owner Review):** NVIDIA's Isaac Sim FAQ ([licensing & commercial use](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/license-faq.html#licensing-and-commercial-use)) states that distributing simulation outputs alone does not require an NVIDIA AI Enterprise license; however, separate [Isaac Sim Asset License](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-isaac-sim-asset.html) and asset-specific terms still govern the exact 6.2 RobotStudio SO-101, SysID camera inputs, and other rendered scene components. Confirm those exact terms, retain required notices, and select the dataset license before public release. No vendor USD or MDL shader bytes are bundled or included in staged dataset packages.
- **NVIDIA USD Assets & MDL Shaders:** No public redistribution permission has been granted for NVIDIA Isaac Sim USD binaries or `OmniPBR.mdl` shaders. Keep `*.usd`/`*.usda`/`*.usdc` ignored in `.gitignore` (with only `!assets/hex_prism.usda` negated).
- **Pretrained Backbone Weights & Fine-Tuned EMA Rights (HOLD Pending Owner Review):** ACT and Diffusion use cached `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`), fetched directly by users from PyTorch Hub under upstream terms (never bundled). [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [TorchVision pre-trained model terms](https://github.com/pytorch/vision#pre-trained-model-license) distinguish pretrained-weight terms from the library BSD-3-Clause license, and [ImageNet](https://www.image-net.org/download) publishes separate access terms for the training images. Those sources do **not** independently establish redistribution rights for fine-tuned derived EMA binaries — obtain owner clearance before choosing a model license or uploading weights.
