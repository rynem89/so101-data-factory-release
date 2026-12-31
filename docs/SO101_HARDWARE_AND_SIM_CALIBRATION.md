# SO-101 geometry, motor references and calibration

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Environment & Cameras](ENVIRONMENT.md)

**Simulation only.** The factory has two SO-101 follower-style arms. This document records the actual simulator contract and links to physical assembly/calibration references. We have not calibrated, identified or operated a physical dual-arm system; do not copy simulation gains or guard thresholds into a servo controller.

## Upstream sources and rights

- TheRobotStudio [SO-ARM100/SO101 simulation documentation](https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/README.md), [new-calibration follower URDF](https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf), [old-calibration URDF](https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_old_calib.urdf), and [upstream license](https://github.com/TheRobotStudio/SO-ARM100/blob/main/LICENSE). Select the follower, not the leader trigger model. The upstream documentation describes the newer zero as mid-range, whereas the older zero corresponds to the extended horizontal pose. These conventions differ; retain the exact upstream revision and all referenced meshes locally. These links are upstream references, not evidence that URDF-to-USD roundtrip was qualified.
- [Feetech manufacturer STS3215 specification A/0, 2020-04-10](https://www.feetechrc.com/Data/feetechrc/upload/file/20200611/6372749961523760249976542.pdf), pp. 3–5. Identify the actual purchased variant by its label; voltage/gear/torque differ among similarly named products.
- [LeRobot SO-101 assembly, servo setup and calibration](https://huggingface.co/docs/lerobot/so101). Follow the current upstream instructions for your installed LeRobot version. Its setup writes motor identities/baudrate in EEPROM; separate calibration determines individual arm zero/range. The physical gripper percentage convention is not a direct radian angle (upstream SO101 simulation README explicitly identifies that gap).
- For the **exact factory** geometry the authoritative inputs are the user-acquired NVIDIA Standard and SysID camera USD assets, not the CAD URDF alone. See [assets and rights](ASSETS_AND_LICENSES.md) and [actual CPU/native hull preparation](BUILD_YOUR_OWN.md#3-local-robot-asset-preparation-external-prerequisite). The proprietary derived USD/MDL is not distributed. Record licensing and hashes; a new URDF import requires a new scene, FK, collision, camera and physics qualification.

## Joint and command contract

The native source articulation and planner agree on physical joint **names**, not assumed simulator index order. The 12D action is an absolute radian target, left six then right six. Look up native names in each arm rather than assuming backend ordering. The following entries are planner hard limits (rounded to six decimal places), not measured hardware stops. Both arms share this table:

| per-arm index | motor ID in upstream follower | native joint | exported left / right key | planner limits (rad) | folded start/return (rad) |
|---:|---:|---|---|---|---:|
| 0 | 1 | shoulder_pan | left_joint_0 / right_joint_0 | -1.919862, +1.919862 | 0 |
| 1 | 2 | shoulder_lift | left_joint_1 / right_joint_1 | -1.745329, +1.745329 | -1.58 |
| 2 | 3 | elbow_flex | left_joint_2 / right_joint_2 | -1.689999, +1.689999 | 1.46 |
| 3 | 4 | wrist_flex | left_joint_3 / right_joint_3 | -1.658063, +1.658063 | 1.10 |
| 4 | 5 | wrist_roll | left_joint_4 / right_joint_4 | -2.743850, +2.841210 | 0 |
| 5 | 6 | gripper | left_gripper_0 / right_gripper_0 | -0.174533, +1.745329 | 0 |

Source: [planner contract](../src/bimanual_so101/schedulegen/contracts.py), [articulation mapping](../src/bimanual_so101/sim/so101_articulation.py), [canonical task constants](../src/bimanual_so101/core/task_contract.py), [named home presets](../configs/home_pose_presets.json). The active benchmark is folded_home_v1, **not** the legacy zero-home default in that presets file. At 20 Hz the planner caps consecutive held targets to 0.035 rad for each arm joint and 0.040 rad for each jaw (0.7/0.8 rad/s command increments, not measured joint velocities); physics runs at 60 Hz. The planner has a separate 0.02 rad arm soft margin; native runtime uses a 0.98 soft-limit factor. Do not conflate these different guards. The actual geometry/collision model reads authored local USD frames/axes/limits in metre/radian coordinates; see [CPU USD model](../src/bimanual_so101/core/so101_model.py). No sign/offset should be inferred from joint names alone.

## Actual motor model versus hardware specifications

| Quantity | Feetech STS3215 physical specification, 6 V / 7.4 V | Current factory simulation |
|---|---|---|
| Speed | 42 / 52 rpm unloaded (about 4.40 / 5.45 rad/s) | 10 rad/s strict guard, not a hardware speed rating |
| Torque | 16.5 / 19.5 kgf cm stall (about 1.62 / 1.91 Nm); 4 / 5 kgf cm rated (~0.39 / 0.49 Nm) | 3.35 Nm combined computed/applied effort guard; exceeds this particular datasheet stall specification |
| Position feedback | 12-bit magnetic, 360° per turn | native radians, authored joint bounds |
| Stiffness and damping | Not supplied as SI joint gains by this datasheet | 17.8 Nm/rad and 0.60 Nm·s/rad implicit actuator parameters |
| Passive friction / armature | Hardware-dependent, must identify | dry friction = dynamic friction = viscous = armature = 0 in active OVPhysX fallback |

Reference torque conversion: 1 kgf cm = 0.0980665 Nm. **A stall rating is not safe continuous torque.** Do not set a physical limit from any simulator guard, CAD URDF effort=10 or simulator stiffness. Feetech values are manufacturer specifications, not measured values from our arms.

The source builder contains a historical positive SysID armature table [0.06762, 0.027645, 0.03772, 0.050714, 0.054898, 0.077625] kg·m², in the six-joint order above. The actual OVPhysX factory overrides that entire table to zero, adds live gravity compensation, retains the implicit actuator proportional/derivative settings and checks the combined torque. Other backend profiles are distinct experiments. See [motor profiles](../src/bimanual_so101/core/task_contract.py), [override and native gravity path](../src/bimanual_so101/sim/newton_runtime.py), and [actual task scene builders](../src/bimanual_so101/sim/task_scene_builders.py). These are previously simulator-matched parameters, not new measurements of a real servo, and zero simulated passive friction is not a statement about the real gearbox.

## Calibration and recreation checklist

1. For simulator reproduction use the exact licensed follower USD chain and hashes. Select the canonical tabletop-parallel bases, folded home and overview/wrist camera profile. Use the CPU blueprint then actual N1 guards and fresh physical certification per [BUILD_YOUR_OWN](BUILD_YOUR_OWN.md); never treat successful parsing as mechanical parity.
2. A separate future real-hardware calibration must follow the official LeRobot assembly/setup/calibration for each uniquely named follower and verify actual voltage/variant, safe operator-controlled motion, mechanical stops and horn offsets. Keep calibration records local (not part of Git). Establish a per-joint measured zero, sign, range and radial conversion, check independent FK landmarks and actual jaw aperture versus encoder before any policy control. Do not command a real arm from the above simulator values.
3. Re-measure both base frames and wrist optics, record actual camera intrinsics/extrinsics and mounting tolerances, and identify a safe physical actuator response by unloaded/loaded experiments under qualified supervision. This repo does not yet supply a real validated encoder-to-SI mapping, measured gains, torque/current thermal limits, physical wrist camera tolerance or controller. No sim-to-real claim. A different physical or simulation calibration needs independently collected and checked evidence.
