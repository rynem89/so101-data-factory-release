# Qualified Simulation Environment (`m16_hybrid_legacy_overhead_v1`)

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [SO-101 Hardware & Calibration](SO101_HARDWARE_AND_SIM_CALIBRATION.md) · [GUI Preview](GUI_PREVIEW.md)

All benchmark results are produced in a **simulation-only**, kit-less **Isaac Lab 3.1.0** + **Newton 1.9.0** runtime using **OVPhysX** physics and **OVRTX RealTimePathTracing** camera sensors.

## Backend Selection & Parity Rationale

| Component | Qualified Choice | Alternative Status |
|---|---|---|
| Physics engine | `ov_physx` (`OvPhysxCfg`, `bounce_threshold_velocity=0.01`, `gpu_max_rigid_patch_count=655360`) | Native Newton `MJWarp` and `Steel` did not pass unchanged grasp/contact parity under identical evaluator thresholds; excluded from headline runs. |
| Motor profile | `ov_physx_fallback` (`kp=17.8`, `kd=0.60`, `effort_limit=3.35 Nm`, `dry_friction=0.0`, `viscous_damping=0.0`, `armature=0.0`, live gravity comp ON) | Preserves exact actuator stiffness/damping and torque limits. |
| Camera renderer | `ovrtx_pathtraced` (`OVRTXRendererCfg`, `RealTimePathTracing`, `FULL_MDL`, `async_rendering=False`, `enable_shadows=True`) | Kept constant across all ACT/Diffusion comparisons for visual fairness. |
| Physics / Control cadence | **60 Hz physics** (`dt = 1/60 s`) / **20 Hz control** (`decimation = 3`) | All action chunks execute 1 command per 3 physics substeps. |

## Action Units & Joint Ordering

- **Action representation:** 12D **absolute held joint targets in radians** (`absolute_q_target_rad`), continuous gripper jaws in `[0.0, 0.7854] rad` (hard limits `[-0.174533, 1.745329] rad`).
- **Canonical 12D order:**
  `left_joint_0..4, left_gripper_0, right_joint_0..4, right_gripper_0`
- **Native USD arm joint order:** `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` (explicitly remapped by name via `to_native_arm_targets` / `from_native_arm_state`).
- **Safety limits:** `effort_limit = 3.35 Nm`, `speed_limit = 10.0 rad/s`, `soft_joint_limit_factor = 0.98`, step-delta planning caps `0.035 rad/tick` (arm) and `0.040 rad/tick` (jaw).

## Folded Home Pose (`folded_home_v1`)

Defined identically in `configs/home_pose_presets.json` and `src/bimanual_so101/core/task_contract.py`:

| Parameter | Value (rad) |
|---|---|
| `q_left_rad` | `[0.0, -1.58, 1.46, 1.1, 0.0, 0.0]` |
| `q_right_rad` | `[0.0, -1.58, 1.46, 1.1, 0.0, 0.0]` |
| `unfold_via_rad` | `[0.0, -0.7, 0.65, 0.35, 0.0, 0.7853981633974483]` |
| `return_jaw_rad` | `0.0` |
| Timing profile (`folded_v1`) | `max_plan_steps=1000`, `strict_max_steps=1050` (52.5 s), `realworld_max_steps=1650` (82.5 s) |

## Scene Geometry, Lighting & Distractors

| Object | Dimensions / Mass | Nominal Pose (env-local m, XYZW) | Friction / Color |
|---|---|---|---|
| Table | `1.20 × 0.80 × 0.05 m` (kinematic) | `(0.0, 0.0, -0.025)` | `0.7 / 0.6`, RGB `(0.35, 0.35, 0.35)`, roughness `0.6` |
| Red Cube (target) | `0.04 m` edge, `0.05 kg` | `(-0.34, -0.04, 0.025)` | `0.9 / 0.9`, RGB `(0.80, 0.10, 0.10)` |
| Blue Basket | `BinFloor` top `z=0.010 m`; walls top `z=0.085 m`; interior `[0.27, 0.41] × [-0.11, 0.03]` | centered `(0.34, -0.04)` | `0.7 / 0.6`, RGB `(0.12, 0.45, 0.65)` |
| Left SO-101 (`tabletop_parallel_v1`) | 197 cooked PhysX hulls | `(-0.25, -0.30, -0.030081)`, quat `(0, 0, 1, 0)` | STS3215 PD `kp=17.8, kd=0.60` |
| Right SO-101 (`tabletop_parallel_v1`) | 197 cooked PhysX hulls | `(0.25, -0.30, -0.030081)`, quat `(0, 0, 1, 0)` | STS3215 PD `kp=17.8, kd=0.60` |
| Open-sky Dome Light | `intensity=2500.0`, color `(0.75, 0.75, 0.75)` | global | Wall panels/ceiling lights omitted in hybrid profile |

**5 rigid non-red distractors** (`configs/clutter_geometry.json`; 4 active sampled per seed, 1 parked on `DistractorParkPad` at `(1.45, 1.45, -0.8)`):
- `Distractor_0`: green 40 mm cube (`65 g`)
- `Distractor_1`: blue 40 mm cube (`70 g`)
- `Distractor_2`: yellow cylinder (`r=20 mm, h=48 mm, 60 g`)
- `Distractor_3`: purple hex prism (`assets/hex_prism.usda`, `r=21 mm, h=46 mm, 75 g`)
- `Distractor_4`: teal tall block (`30 × 30 × 64 mm, 85 g`)

## Calibrated 3-Camera Rig (`480 × 480 @ 20 Hz`, Synchronized)

All three cameras render synchronously (`update_period=0.0`, `update_latest_camera_pose=True`, `async_rendering=False`, `render_interval=3`).

| Stream | Preset ID | Resolution / FPS | Focal / Aperture (mm) | Extrinsic / Frame |
|---|---|---:|---:|---|
| `overview` | `legacy_overhead_v1` | `480×480 / 20` | `16.5 / 20.955` (`fx=fy=377.95`) | World ROS `(0.0, -0.05, 0.90)`, quat `(1, 0, 0, 0)` XYZW |
| `left_wrist` | `wide_bimanual_v1` | `480×480 / 20` | `8.0 / 20.955` (`fx=fy=183.25`) | `Left_Robot/gripper/m16_optical`, `pan_right=10°`, `pitch=0°`, `clip=(0.001, 10.0)` |
| `right_wrist` | `wide_bimanual_v1` | `480×480 / 20` | `8.0 / 20.955` (`fx=fy=183.25`) | `Right_Robot/gripper/m16_optical`, `pan_right=10°`, `pitch=0°`, `clip=(0.001, 10.0)` |

### Clarification on Production vs Diagnostic Wrist Optical Offset (`+18 mm`)
- In the **active production profile** (`m16_hybrid_legacy_overhead_v1`, used by `clean100` and every verified ACT/Diffusion config), **`wrist_optical_shift_m = 0.0` is strictly enforced**. Non-zero shifts raise `ValueError` unless `diagnostic_only=True`.
- Only the visual-only camera mount mesh (`gripper/visuals/camera_mount`) uses the `v2_clearance` offset `[0.0, 0.005, 0.006] m`.
- A `+18 mm` optical shift (`M16_DIAGNOSTIC_WRIST_OPTICAL_SHIFT_M = 0.018`) exists solely as a diagnostic ablation constant and on an unused standalone asset pinhole; it is **not** active in `clean100` or verified Diffusion/ACT runs.

## Environment Lock Files & External Robot Asset Setup
- Simulation & evaluation: [configs/requirements-sim.txt](../configs/requirements-sim.txt) (`isaaclab==3.1.0`, `newton==1.9.0`, `torch==2.11.0+cu130`).
- LeRobot training & PolicyWire server: [configs/requirements-lerobot.txt](../configs/requirements-lerobot.txt) (`lerobot==0.7.1`, `torch==2.15.0`).
- **External `portable_dual_assets` bundle (`75.41 MiB`, excluded from Git for `< 1 MiB` size cap):** The 19 RobotStudio Standard/SysID USD inputs are **Apache 2.0** (with `17` `OmniPBR` prim references only — **zero `.mdl` shader bytes**). Verify an existing bundle with `scripts/prepare_portable_dual_assets.py --verify-bundle "$SO101_ASSET_ROOT"` (or bootstrap via `--bootstrap-hf rynem8/so101-newton-assets@3998a4ca76cc18dca497e38c00291f0161b26ba3 --out-dir "$SO101_ASSET_ROOT"`). Only legacy full-rebuild Stage B uses `scripts/readback_physx_hulls_kit.py`. See [Assets & Licenses](ASSETS_AND_LICENSES.md).
