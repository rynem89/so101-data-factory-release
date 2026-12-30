"""Pure-CPU calibrated-equivalent kinematic pose-pack generator and parity verifier.

Zero USD, Kit, Torch, or GPU dependencies for generation. Computes USD-env-local gripper,
wrist, canonical TCP (``[0.014100000381469786, 0.0, -0.09]`` with identity rotation matching
``SO101Model.tcp_pose``), and exact wrist-camera housing AABB table clearance via
``wrist_cam_clearance_local``. Explicitly marked as a pure-CPU kinematic reference pack
(never physical certification and never a substitute for ``dual_assets.make_calibrated_model``
in live Stage 1/2/eval).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.arm_layouts import (
    arm_layout_base_matrices,
    validate_arm_layout_preset,
)
from bimanual_so101.core.home_poses import (
    home_pose_q_2x6,
    home_pose_unfold_via_6,
    validate_home_pose_preset,
)
from bimanual_so101.core.task_contract import STRICT_WRIST_CAM_CLEARANCE_M
from bimanual_so101.evaluation.eval_safety_guards import wrist_cam_clearance_local
from bimanual_so101.schedulegen.arm_layouts import T_SG_FROM_USD
from bimanual_so101.schedulegen.contracts import (
    GRIPPER_LIMITS_RAD,
    SINGLE_ARM_LIMITS_RAD,
)
from bimanual_so101.schedulegen.kinematics import forward_kinematics, use_arm_layout

POSE_PACK_SCHEMA: str = "so101_cpu_equivalent_pose_pack_v1"
CANONICAL_TCP_OFFSET_GRIPPER_M: tuple[float, float, float] = (0.014100000381469786, 0.0, -0.09)
_SUPPORTED_POSE_PACK_TASKS: tuple[str, ...] = (
    "cube_handover_v1",
    "cube_stack_v1",
    "cooperative_stack_native_v0",
    "bimanual_cube_sort_v1",
    "multicolor_cube_sort_v1",
    "cooperative_stack_bimanual_v1",
    "cooperative_stack_bimanual_supported_v0",
)
_T_USD_FROM_SG: np.ndarray = np.linalg.inv(T_SG_FROM_USD)
_T_GRIPPER_TO_TCP_CANONICAL: np.ndarray = np.eye(4, dtype=np.float64)
_T_GRIPPER_TO_TCP_CANONICAL[:3, 3] = np.asarray(CANONICAL_TCP_OFFSET_GRIPPER_M, dtype=np.float64)


def _so101_limits_2x6x2() -> np.ndarray:
    arm_lim = np.asarray(SINGLE_ARM_LIMITS_RAD, dtype=np.float64)  # (5, 2)
    grip_lim = np.asarray([GRIPPER_LIMITS_RAD], dtype=np.float64)  # (1, 2)
    one = np.vstack([arm_lim, grip_lim])  # (6, 2)
    return np.stack([one, one], axis=0)


def _mat_to_pose7_xyzw(T: np.ndarray) -> np.ndarray:
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()
    return np.r_[T[:3, 3], quat].astype(np.float64)


def _evaluate_pose_cpu(name: str, q_12: np.ndarray, layout: str, limits_2x6x2: np.ndarray) -> dict[str, Any]:
    q2 = np.asarray(q_12, dtype=np.float64).reshape(2, 6)
    tcp_2x4x4 = np.zeros((2, 4, 4), dtype=np.float64)
    grip_2x4x4 = np.zeros((2, 4, 4), dtype=np.float64)
    wrist_2x3 = np.zeros((2, 3), dtype=np.float64)
    cam_clr = np.zeros(2, dtype=np.float64)
    origin_zero = np.zeros((1, 3), dtype=np.float64)

    with use_arm_layout(layout):
        for arm_idx, arm_name in ((0, "left"), (1, "right")):
            fk_sg = forward_kinematics(q2[arm_idx, :5], arm_name, arm_layout_preset=layout)
            T_grip = _T_USD_FROM_SG @ fk_sg.T_gripper
            T_wrist = _T_USD_FROM_SG @ fk_sg.T_links[-2]
            T_tcp = T_grip @ _T_GRIPPER_TO_TCP_CANONICAL
            grip_2x4x4[arm_idx] = T_grip
            tcp_2x4x4[arm_idx] = T_tcp
            wrist_2x3[arm_idx] = T_wrist[:3, 3]
            cam_clr[arm_idx] = float(wrist_cam_clearance_local(_mat_to_pose7_xyzw(T_grip)[None, :], origin_zero, table_z_m=0.0)[0])

    low_m = q2 - limits_2x6x2[:, :, 0]
    hi_m = limits_2x6x2[:, :, 1] - q2
    min_margin_rad = float(np.minimum(low_m, hi_m).min())
    return {
        "name": str(name),
        "q_12_rad": q2.reshape(12).tolist(),
        "tcp_2x4x4": tcp_2x4x4.tolist(),
        "gripper_2x4x4": grip_2x4x4.tolist(),
        "wrist_2x3": wrist_2x3.tolist(),
        "wrist_cam_clearance_m_2": cam_clr.tolist(),
        "wrist_cam_clearance_ok": bool(float(np.min(cam_clr)) >= float(STRICT_WRIST_CAM_CLEARANCE_M)),
        "within_joint_limits": bool(min_margin_rad >= -1e-6),
        "min_joint_margin_deg": float(np.degrees(min_margin_rad)),
    }


def _collect_reference_joint_poses(task_id: str, home_pose_preset: str, arm_layout_preset: str) -> list[tuple[str, np.ndarray]]:
    poses: list[tuple[str, np.ndarray]] = []
    q_home = home_pose_q_2x6(home_pose_preset)
    poses.append((f"home:{home_pose_preset}", q_home.reshape(12)))
    if home_pose_preset != "folded_home_v1":
        poses.append(("home:folded_home_v1", home_pose_q_2x6("folded_home_v1").reshape(12)))
    if home_pose_preset != "home_zero_v1":
        poses.append(("home:home_zero_v1", home_pose_q_2x6("home_zero_v1").reshape(12)))
    via = home_pose_unfold_via_6(home_pose_preset)
    if via is not None:
        v6 = np.asarray(via, dtype=np.float64).reshape(6)
        poses.append((f"unfold_via:{home_pose_preset}", np.concatenate([v6, v6])))

    # Add safe mid-range symmetric workspace inspection poses for richer kinematic parity coverage.
    ready_left = np.array([0.0, -0.55, 0.70, 0.90, 0.0, 0.55], dtype=np.float64)
    ready_right = np.array([0.0, -0.55, 0.70, 0.90, 0.0, 0.55], dtype=np.float64)
    if task_id in ("cube_stack_v1", "cooperative_stack_native_v0"):
        poses.append(("task_ref:cube_stack_left_ready_right_parked", np.concatenate([ready_left, q_home[1]])))
        pre_stack = np.array([-0.35, -0.35, 0.55, 1.05, 0.0, 0.30], dtype=np.float64)
        poses.append(("task_ref:cube_stack_left_elevated_right_parked", np.concatenate([pre_stack, q_home[1]])))
    elif task_id == "bimanual_cube_sort_v1":
        poses.append(("task_ref:bimanual_sort_dual_ready", np.concatenate([ready_left, ready_right])))
        sym_l = np.array([0.25, -0.35, 0.55, 1.05, 0.0, 0.35], dtype=np.float64)
        sym_r = np.array([-0.25, -0.35, 0.55, 1.05, 0.0, 0.35], dtype=np.float64)
        poses.append(("task_ref:bimanual_sort_dual_elevated", np.concatenate([sym_l, sym_r])))
    else:
        poses.append(("task_ref:cube_handover_dual_ready", np.concatenate([ready_left, ready_right])))
        ho_l = np.array([0.20, -0.30, 0.45, 0.95, 0.0, 0.25], dtype=np.float64)
        ho_r = np.array([-0.20, -0.30, 0.45, 0.95, 0.0, 0.75], dtype=np.float64)
        poses.append((f"task_ref:cube_handover_mid_{arm_layout_preset}", np.concatenate([ho_l, ho_r])))
    return poses


def build_cpu_equivalent_pose_pack(
    *,
    arm_layout_preset: str = "tabletop_parallel_v1",
    home_pose_preset: str = "folded_home_v1",
    task_id: str = "cube_handover_v1",
) -> dict[str, Any]:
    """Build a deterministic pure-CPU kinematic pose-pack matching canonical calibrated USD frames."""
    layout = validate_arm_layout_preset(arm_layout_preset)
    hp = validate_home_pose_preset(home_pose_preset)
    if task_id not in _SUPPORTED_POSE_PACK_TASKS:
        raise ValueError(f"Unsupported pose-pack task_id {task_id!r}; expected one of {_SUPPORTED_POSE_PACK_TASKS}")

    t_left, t_right = arm_layout_base_matrices(layout)
    limits_2x6x2 = _so101_limits_2x6x2()
    raw_poses = _collect_reference_joint_poses(task_id, hp, layout)
    poses = [_evaluate_pose_cpu(name, q12, layout, limits_2x6x2) for name, q12 in raw_poses]

    body = {
        "schema_version": POSE_PACK_SCHEMA,
        "evidence_tier": "cpu_kinematic_pose_pack_no_physics",
        "task_id": task_id,
        "arm_layout_preset": layout,
        "home_pose_preset": hp,
        "left_base_4x4": t_left.tolist(),
        "right_base_4x4": t_right.tolist(),
        "tcp_offset_gripper_m": list(CANONICAL_TCP_OFFSET_GRIPPER_M),
        "strict_wrist_cam_clearance_m": float(STRICT_WRIST_CAM_CLEARANCE_M),
        "poses": poses,
        "gpu_touched": False,
        "physical_certification": False,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return {**body, "pose_pack_sha256": digest}


def verify_pose_pack_against_calibrated_model(
    pose_pack: Mapping[str, Any],
    model: Any,
    *,
    arm_layout_preset: str | None = None,
    pos_tol_m: float = 1e-6,
    rot_tol: float = 1e-6,
    clr_tol_m: float = 1e-6,
) -> dict[str, Any]:
    """Verify every pose in a CPU pose-pack against a calibrated ``SO101Model`` (fail-closed)."""
    from bimanual_so101.core.arm_layouts import configure_model_for_arm_layout

    if pose_pack.get("schema_version") != POSE_PACK_SCHEMA:
        raise ValueError(f"Unexpected pose_pack schema_version: {pose_pack.get('schema_version')!r}")
    layout = validate_arm_layout_preset(arm_layout_preset or pose_pack.get("arm_layout_preset"))
    if layout != pose_pack.get("arm_layout_preset"):
        raise ValueError(
            f"pose_pack arm_layout_preset {pose_pack.get('arm_layout_preset')!r} != expected {layout!r}"
        )
    poses = pose_pack.get("poses")
    if not isinstance(poses, Sequence) or not poses:
        raise ValueError("pose_pack must contain non-empty 'poses' list")

    t_left, t_right = configure_model_for_arm_layout(model, layout)
    origin_zero = np.zeros((1, 3), dtype=np.float64)
    max_pos_err = 0.0
    max_rot_err = 0.0
    max_clr_err = 0.0
    for entry in poses:
        name = str(entry["name"])
        q2 = np.asarray(entry["q_12_rad"], dtype=np.float64).reshape(2, 6)
        exp_tcp = np.asarray(entry["tcp_2x4x4"], dtype=np.float64)
        exp_grip = np.asarray(entry["gripper_2x4x4"], dtype=np.float64)
        exp_wrist = np.asarray(entry["wrist_2x3"], dtype=np.float64)
        exp_clr = np.asarray(entry["wrist_cam_clearance_m_2"], dtype=np.float64)
        for arm_idx, base in ((0, t_left), (1, t_right)):
            fk_m = model.fk(q2[arm_idx], base)
            tcp_m = model.tcp_pose(q2[arm_idx], base)
            grip_m = fk_m["gripper"]
            wrist_m = fk_m["wrist"][:3, 3]
            clr_m = float(
                wrist_cam_clearance_local(_mat_to_pose7_xyzw(grip_m)[None, :], origin_zero, table_z_m=0.0)[0]
            )
            p_err = max(
                float(np.max(np.abs(tcp_m[:3, 3] - exp_tcp[arm_idx, :3, 3]))),
                float(np.max(np.abs(grip_m[:3, 3] - exp_grip[arm_idx, :3, 3]))),
                float(np.max(np.abs(wrist_m - exp_wrist[arm_idx]))),
            )
            r_err = max(
                float(np.max(np.abs(tcp_m[:3, :3] - exp_tcp[arm_idx, :3, :3]))),
                float(np.max(np.abs(grip_m[:3, :3] - exp_grip[arm_idx, :3, :3]))),
            )
            c_err = abs(clr_m - float(exp_clr[arm_idx]))
            max_pos_err = max(max_pos_err, p_err)
            max_rot_err = max(max_rot_err, r_err)
            max_clr_err = max(max_clr_err, c_err)
            if p_err > float(pos_tol_m) or r_err > float(rot_tol) or c_err > float(clr_tol_m):
                raise ValueError(
                    f"Pose-pack parity mismatch on {name!r} arm={arm_idx}: "
                    f"pos_err={p_err:.3e}m, rot_err={r_err:.3e}, clr_err={c_err:.3e}m"
                )
    return {
        "verified": True,
        "arm_layout_preset": layout,
        "pose_count": len(poses),
        "max_pos_err_m": float(max_pos_err),
        "max_rot_err": float(max_rot_err),
        "max_clr_err_m": float(max_clr_err),
    }


__all__ = [
    "CANONICAL_TCP_OFFSET_GRIPPER_M",
    "POSE_PACK_SCHEMA",
    "build_cpu_equivalent_pose_pack",
    "verify_pose_pack_against_calibrated_model",
]
