"""Pure-CPU 60 Hz native task evaluators for multi-object rigid SO-101 tasks.

Implements:
  - ``MultiObjectFrame``: explicit multi-object native physics frame contract.
  - ``CubeStackTaskEvaluator``: left-only stacking of ``RedCube`` onto
    ``BlueBaseBlock`` with strict right-arm parked and base-block stability checks.
  - ``BimanualCubeSortTaskEvaluator``: simultaneous dual-arm placement of
    ``RedCubeLeft`` onto ``LeftTargetPad`` and ``BlueCubeRight`` onto
    ``RightTargetPad`` with zero cross-arm or wrong-cube contacts.

Zero Kit, Torch, CUDA, or simulator imports. Evaluates strictly from explicit
native physics observations — never expert phase guesses or synthetic defaults.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.home_poses import DEFAULT_HOME_POSE_PRESET, home_pose_q_2x6, validate_home_pose_preset
from bimanual_so101.core.quaternions import wxyz_to_xyzw, xyzw_to_wxyz
from bimanual_so101.core.task_contract import (
    STRICT_EFFORT_LIMIT_NM,
    STRICT_HOME_TOL_DEG,
    STRICT_SPEED_LIMIT_RAD_S,
    STRICT_WRIST_CAM_CLEARANCE_M,
)


def _quat_wxyz_tilt_deg(quat_wxyz: np.ndarray) -> float:
    rot = Rotation.from_quat(np.roll(np.asarray(quat_wxyz, dtype=np.float64), -1)).as_matrix()
    cos_z = float(np.clip(rot[2, 2], -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_z)))


def _quat_wxyz_err_deg(actual_wxyz: np.ndarray, expected_wxyz: np.ndarray) -> float:
    r_act = Rotation.from_quat(np.roll(np.asarray(actual_wxyz, dtype=np.float64), -1)).as_matrix()
    r_exp = Rotation.from_quat(np.roll(np.asarray(expected_wxyz, dtype=np.float64), -1)).as_matrix()
    return float(np.degrees(Rotation.from_matrix(r_exp.T @ r_act).magnitude()))


def _pair_force(pair_forces: Mapping[tuple[str, str], float], a: str, b: str) -> float:
    if (a, b) in pair_forces:
        return float(pair_forces[(a, b)])
    if (b, a) in pair_forces:
        return float(pair_forces[(b, a)])
    return 0.0


@dataclass
class MultiObjectFrame:
    """Explicit multi-object 60 Hz physics frame (object states use WXYZ quaternions)."""

    t_s: float
    objects: dict[str, np.ndarray]  # name -> (13,) [xyz, wxyz, linvel, angvel]
    q: np.ndarray  # (2, 6) rad
    qd: np.ndarray  # (2, 6) rad/s
    target: np.ndarray  # (2, 6) rad
    effort: np.ndarray  # (2, 6) N*m
    gravity: np.ndarray  # (2, 6) N*m
    tcp: np.ndarray  # (2, 4, 4)
    desired_tcp: np.ndarray  # (2, 4, 4)
    wrist: np.ndarray  # (2, 3)
    object_pad_forces: dict[str, np.ndarray]  # name -> (2, 2) [L/R, gripper/jaw] N
    pair_forces: dict[tuple[str, str], float]  # canonical normal forces N
    contacts: tuple[tuple[str, str, float], ...]  # (src_label, dst_label, force_N)
    wrist_cam_clearance_m: np.ndarray | None = None  # (2,) measured [left, right] housing AABB Z clearance m

    def validate(self, required_objects: Sequence[str] = (), *, require_measured_kinematics: bool = False) -> None:
        if not np.isfinite(self.t_s):
            raise ValueError("nonfinite_physics_observation:t_s")
        for obj_name in required_objects:
            if obj_name not in self.objects:
                raise ValueError(f"missing_object_state:{obj_name}")
            if obj_name not in self.object_pad_forces:
                raise ValueError(f"missing_object_pad_forces:{obj_name}")
        for obj_name, st in self.objects.items():
            arr = np.asarray(st, dtype=np.float64)
            if arr.shape != (13,) or not np.isfinite(arr).all():
                raise ValueError(f"invalid_object_state:{obj_name}")
            if abs(float(np.linalg.norm(arr[3:7])) - 1.0) > 1e-3:
                raise ValueError(f"invalid_object_quaternion:{obj_name}")
        for obj_name, pf in self.object_pad_forces.items():
            arr = np.asarray(pf, dtype=np.float64)
            if arr.shape != (2, 2) or not np.isfinite(arr).all():
                raise ValueError(f"invalid_object_pad_forces:{obj_name}")
            if np.any(arr < 0.0):
                raise ValueError(f"negative_contact_magnitude:{obj_name}")
        shapes = {
            "q": (2, 6),
            "qd": (2, 6),
            "target": (2, 6),
            "effort": (2, 6),
            "gravity": (2, 6),
            "tcp": (2, 4, 4),
            "desired_tcp": (2, 4, 4),
            "wrist": (2, 3),
        }
        for field_name, exp_shape in shapes.items():
            arr = np.asarray(getattr(self, field_name), dtype=np.float64)
            if arr.shape != exp_shape or not np.isfinite(arr).all():
                raise ValueError(f"invalid_physics_shape_or_nonfinite:{field_name}")
        if self.wrist_cam_clearance_m is not None:
            clr = np.asarray(self.wrist_cam_clearance_m, dtype=np.float64)
            if clr.shape != (2,) or not np.isfinite(clr).all():
                raise ValueError("invalid_physics_shape_or_nonfinite:wrist_cam_clearance_m")
        if require_measured_kinematics:
            if self.wrist_cam_clearance_m is None:
                raise ValueError("missing_wrist_camera_clearance")
            eye4 = np.eye(4, dtype=np.float64)
            eye3 = np.eye(3, dtype=np.float64)
            for label, mat_pair in (("tcp", self.tcp), ("desired_tcp", self.desired_tcp)):
                for arm_i in (0, 1):
                    mat = np.asarray(mat_pair[arm_i], dtype=np.float64)
                    if np.allclose(mat, eye4):
                        raise ValueError(f"placeholder_uncalibrated_kinematics:{label}_identity")
                    if float(np.max(np.abs(mat[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-4:
                        raise ValueError(f"invalid_se3_transform:{label}")
                    rot = mat[:3, :3]
                    if float(np.max(np.abs(rot.T @ rot - eye3))) > 1e-2 or abs(float(np.linalg.det(rot)) - 1.0) > 1e-2:
                        raise ValueError(f"invalid_se3_rotation:{label}")
            if np.allclose(self.wrist[0], 0.0) or np.allclose(self.wrist[1], 0.0):
                raise ValueError("placeholder_uncalibrated_kinematics:wrist_zeros")
        for (pa, pb), force in self.pair_forces.items():
            if not isinstance(pa, str) or not isinstance(pb, str) or not np.isfinite(force) or float(force) < 0.0:
                raise ValueError(f"invalid_pair_force:{pa}:{pb}")
        for src, dst, force in self.contacts:
            if not isinstance(src, str) or not isinstance(dst, str) or not np.isfinite(force) or float(force) < 0.0:
                raise ValueError(f"invalid_contact_entry:{src}:{dst}")


def make_multi_object_frame(
    *,
    t_s: float,
    objects_xyzw: Mapping[str, Sequence[float] | np.ndarray],
    left_names: Sequence[str],
    right_names: Sequence[str],
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    tcp: np.ndarray,
    desired_tcp: np.ndarray,
    wrist: np.ndarray,
    object_pad_forces: Mapping[str, np.ndarray],
    pair_forces: Mapping[tuple[str, str], float],
    contacts: Sequence[tuple[str, str, float]],
    wrist_cam_clearance_m: Sequence[float] | np.ndarray | None = None,
    require_measured_kinematics: bool = False,
) -> MultiObjectFrame:
    """Convert native XYZW object states and arm vectors into a validated ``MultiObjectFrame``."""
    from bimanual_so101.sim.m16_contract import from_native_state

    objs_wxyz: dict[str, np.ndarray] = {}
    for name, raw in objects_xyzw.items():
        c = np.asarray(raw, dtype=np.float64)
        if c.shape != (13,) or not np.isfinite(c).all():
            raise ValueError(f"Invalid native XYZW object state for {name!r}: shape={c.shape}")
        c = c.copy()
        c[3:7] = c[[6, 3, 4, 5]]
        objs_wxyz[str(name)] = c
    joints = {
        k: from_native_state(left[k], right[k], left_names, right_names).reshape(2, 6)
        for k in ("q", "qd", "target", "effort", "gravity")
    }
    clr_arr = (
        np.asarray(wrist_cam_clearance_m, dtype=np.float64).copy()
        if wrist_cam_clearance_m is not None
        else None
    )
    frame = MultiObjectFrame(
        t_s=float(t_s),
        objects=objs_wxyz,
        tcp=np.asarray(tcp, dtype=np.float64),
        desired_tcp=np.asarray(desired_tcp, dtype=np.float64),
        wrist=np.asarray(wrist, dtype=np.float64),
        object_pad_forces={str(k): np.asarray(v, dtype=np.float64).copy() for k, v in object_pad_forces.items()},
        pair_forces={(str(a), str(b)): float(v) for (a, b), v in pair_forces.items()},
        contacts=tuple((str(s), str(d), float(f)) for s, d, f in contacts),
        wrist_cam_clearance_m=clr_arr,
        **joints,
    )
    frame.validate(tuple(objs_wxyz.keys()), require_measured_kinematics=require_measured_kinematics)
    return frame


# ---------------------------------------------------------------------------
# Cube Stacking Evaluator (cube_stack_v1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CubeStackEvalSpec:
    physics_dt: float = 1.0 / 60.0
    contact_N: float = 0.05
    lift_hold_s: float = 0.5
    settle_hold_s: float = 0.5
    retreat_hold_s: float = 1.0
    lift_min_z_m: float = 0.060
    stack_xy_tol_m: float = 0.018
    stack_dz_min_m: float = 0.036
    stack_dz_max_m: float = 0.045
    base_max_xy_drift_m: float = 0.025
    base_max_tilt_deg: float = 15.0
    top_max_tilt_deg: float = 15.0
    home_tol_deg: float = STRICT_HOME_TOL_DEG
    parked_right_tol_deg: float = STRICT_HOME_TOL_DEG
    effort_limit_Nm: float = STRICT_EFFORT_LIMIT_NM
    speed_limit_rad_s: float = STRICT_SPEED_LIMIT_RAD_S
    wrist_cam_clearance_m: float = STRICT_WRIST_CAM_CLEARANCE_M
    timeout_s: float = 120.0


def _normalize_limits_2x6x2(limits: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(limits, dtype=np.float64)
    if arr.shape == (6, 2):
        return np.stack([arr, arr], axis=0)
    if arr.shape == (12, 2):
        return arr.reshape(2, 6, 2)
    if arr.shape == (2, 6, 2):
        return arr.copy()
    raise ValueError(f"Expected joint limits shape (6, 2), (12, 2), or (2, 6, 2), got {arr.shape}")


class CubeStackTaskEvaluator:
    """Strict 60 Hz evaluator for ``cube_stack_v1`` (left stacks ``RedCube`` on ``BlueBaseBlock``)."""

    REQUIRED_OBJECTS: tuple[str, ...] = ("RedCube", "BlueBaseBlock")

    def __init__(
        self,
        limits: Sequence[Sequence[float]] | np.ndarray,
        adjacent: Any,
        *,
        spec: CubeStackEvalSpec = CubeStackEvalSpec(),
        home_pose_preset: str = "folded_home_v1",
    ) -> None:
        self.limits = _normalize_limits_2x6x2(limits)
        self.adjacent = set(adjacent)
        self.spec = spec
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.reset_state()

    def reset_state(self) -> None:
        self.reset_verified = False
        self.flags: dict[str, bool] = {
            "left_pickup_lift": False,
            "stacked_on_base": False,
            "right_arm_parked": True,
            "retreat_home_settled": False,
        }
        self.dwell: dict[str, float] = {"lift": 0.0, "stack": 0.0, "retreat": 0.0}
        self.max_dwell_s: dict[str, float] = {"lift": 0.0, "stack": 0.0, "retreat": 0.0}
        self.failure: str | None = None
        self.start_t_s = 0.0
        self.last_t_s: float | None = None
        self.elapsed_s = 0.0
        self.max_speed = 0.0
        self.max_effort = 0.0
        self.max_right_drift_deg = 0.0
        self.max_base_drift_m = 0.0
        self.min_wrist_cam_clearance_m = float("inf")
        self.max_tcp_tracking_mm = np.zeros(2, dtype=np.float64)
        self.collision_violations = 0
        self.initial_base_xy: np.ndarray | None = None
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    @property
    def phase(self) -> str:
        if self.flags["retreat_home_settled"]:
            return "stack_home_settled"
        if self.flags["stacked_on_base"]:
            return "stacked_on_base"
        if self.flags["left_pickup_lift"]:
            return "left_pickup_lift"
        return "approach"

    @property
    def success(self) -> bool:
        return bool(self.reset_verified and self.failure is None and all(self.flags.values()))

    def reset(
        self,
        frame: MultiObjectFrame,
        expected_red_xy: Sequence[float],
        expected_base_xy: Sequence[float],
        *,
        expected_red_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        expected_base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        try:
            frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
            red = np.asarray(frame.objects["RedCube"], dtype=np.float64)
            base = np.asarray(frame.objects["BlueBaseBlock"], dtype=np.float64)
            r_xy_exp = np.asarray(expected_red_xy, dtype=np.float64)
            b_xy_exp = np.asarray(expected_base_xy, dtype=np.float64)
            if r_xy_exp.shape != (2,) or b_xy_exp.shape != (2,):
                raise ValueError("expected_red_xy and expected_base_xy must have shape (2,)")
            if float(frame.t_s) < 0.0:
                raise ValueError("negative_frame_timestamp")
        except ValueError as exc:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"CubeStack reset prerequisite failed: {exc}") from exc

        red_pos_err = float(np.linalg.norm(red[:3] - np.r_[r_xy_exp, 0.020]))
        base_pos_err = float(np.linalg.norm(base[:3] - np.r_[b_xy_exp, 0.020]))
        red_ang_err = _quat_wxyz_err_deg(red[3:7], np.asarray(expected_red_quat_wxyz, dtype=np.float64))
        base_ang_err = _quat_wxyz_err_deg(base[3:7], np.asarray(expected_base_quat_wxyz, dtype=np.float64))
        home_err_rad = float(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))
        red_table_n = _pair_force(frame.pair_forces, "RedCube", "Table")
        base_table_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        red_base_n = _pair_force(frame.pair_forces, "RedCube", "BlueBaseBlock")
        max_pad_n = max(float(np.max(frame.object_pad_forces[k])) for k in self.REQUIRED_OBJECTS)
        min_cam_clr_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))

        metrics = {
            "red_pos_err_mm": red_pos_err * 1000.0,
            "base_pos_err_mm": base_pos_err * 1000.0,
            "red_ang_err_deg": red_ang_err,
            "base_ang_err_deg": base_ang_err,
            "home_err_deg": float(np.degrees(home_err_rad)),
            "red_table_n": red_table_n,
            "base_table_n": base_table_n,
            "red_base_n": red_base_n,
            "max_pad_n": max_pad_n,
            "min_wrist_cam_clearance_m": min_cam_clr_m,
        }
        if (
            red_pos_err > 0.002
            or base_pos_err > 0.002
            or red_ang_err > 1.0
            or base_ang_err > 1.0
            or home_err_rad > np.deg2rad(1.0)
            or float(np.max(np.abs(frame.qd))) > 0.025
            or float(np.linalg.norm(red[7:10])) > 0.025
            or float(np.linalg.norm(base[7:10])) > 0.025
            or float(np.linalg.norm(red[10:13])) > 0.1
            or float(np.linalg.norm(base[10:13])) > 0.1
            or max_pad_n >= self.spec.contact_N
            or red_base_n >= self.spec.contact_N
            or min_cam_clr_m < self.spec.wrist_cam_clearance_m
            or not (0.30 < red_table_n < 0.70)
            or not (0.45 < base_table_n < 0.95)
        ):
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"CubeStack reset check failed: {metrics}")

        self.reset_state()
        self.reset_metrics = metrics
        self.initial_base_xy = base[:2].copy()
        self.start_t_s = float(frame.t_s)
        self.last_t_s = float(frame.t_s)
        self.min_wrist_cam_clearance_m = min_cam_clr_m
        self.reset_verified = True

    def update(self, frame: MultiObjectFrame) -> None:
        if self.failure is not None:
            return
        if not self.reset_verified or self.initial_base_xy is None or self.last_t_s is None:
            self._fail("reset_required")
            return
        try:
            frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
        except ValueError as exc:
            self._fail(str(exc))
            return

        obs_dt = float(frame.t_s) - float(self.last_t_s)
        if obs_dt <= 0.0 or abs(obs_dt - self.spec.physics_dt) > 1e-3:
            self._fail("invalid_frame_timestamp")
            return
        dt = obs_dt
        self.last_t_s = float(frame.t_s)
        self.elapsed_s = float(frame.t_s) - float(self.start_t_s)
        cam_clr_min = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        self.min_wrist_cam_clearance_m = min(self.min_wrist_cam_clearance_m, cam_clr_min)
        self.max_tcp_tracking_mm = np.maximum(
            self.max_tcp_tracking_mm,
            np.linalg.norm(frame.tcp[:, :3, 3] - frame.desired_tcp[:, :3, 3], axis=1) * 1000.0,
        )
        if cam_clr_min < self.spec.wrist_cam_clearance_m:
            self._fail("wrist_camera_clearance_clip")
            return
        self.max_speed = max(self.max_speed, float(np.abs(frame.qd).max()))
        self.max_effort = max(self.max_effort, float(np.abs(frame.effort).max()))
        if self.max_speed > self.spec.speed_limit_rad_s + 0.05 or self.max_effort > self.spec.effort_limit_Nm + 0.05:
            self._fail("actuator_limit")
            return
        if np.any(frame.q < self.limits[:, :, 0] - 0.001) or np.any(frame.q > self.limits[:, :, 1] + 0.001):
            self._fail("joint_position_limit")
            return

        # Right arm must remain parked throughout the entire stacking episode.
        right_drift_deg = float(np.degrees(np.max(np.abs(frame.q[1, :5] - self.home_q_2x5[1]))))
        self.max_right_drift_deg = max(self.max_right_drift_deg, right_drift_deg)
        if right_drift_deg >= self.spec.parked_right_tol_deg:
            self.flags["right_arm_parked"] = False
            self._fail("right_arm_unparked")
            return

        # Forbidden contact audit: ONLY base:Table, same-arm adjacent, and left/{gripper,jaw}:RedCube.
        for src, dst, force in frame.contacts:
            if force < self.spec.contact_N or src == dst:
                continue
            if "/" not in src and "/" in dst:
                src, dst = dst, src
            if "/" not in src:
                continue
            side, body = src.split("/", 1)
            allowed = dst == "Table" and body == "base"
            if "/" in dst:
                other_side, other_body = dst.split("/", 1)
                allowed |= side == other_side and frozenset((body, other_body)) in self.adjacent
            if dst == "RedCube" and side == "left" and body in ("gripper", "jaw"):
                allowed = True
            if not allowed:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{src}:{dst}")
                return

        red = frame.objects["RedCube"]
        base = frame.objects["BlueBaseBlock"]
        if float(red[2]) < -0.02 or float(base[2]) < -0.02:
            self._fail("object_fell_off_table")
            return

        base_drift_m = float(np.linalg.norm(base[:2] - self.initial_base_xy))
        base_tilt_deg = _quat_wxyz_tilt_deg(base[3:7])
        self.max_base_drift_m = max(self.max_base_drift_m, base_drift_m)
        if base_drift_m > self.spec.base_max_xy_drift_m or base_tilt_deg > self.spec.base_max_tilt_deg:
            self._fail("base_block_displaced")
            return

        red_pads = frame.object_pad_forces["RedCube"]
        left_support = float(np.min(red_pads[0])) >= self.spec.contact_N
        no_pads_red = float(np.max(red_pads)) < self.spec.contact_N
        red_base_n = _pair_force(frame.pair_forces, "RedCube", "BlueBaseBlock")
        red_table_n = _pair_force(frame.pair_forces, "RedCube", "Table")
        base_table_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")

        lifted = float(red[2]) >= self.spec.lift_min_z_m and left_support
        self.dwell["lift"] = self.dwell["lift"] + dt if lifted else 0.0
        self.max_dwell_s["lift"] = max(self.max_dwell_s["lift"], self.dwell["lift"])
        if self.dwell["lift"] + 1e-9 >= self.spec.lift_hold_s:
            self.flags["left_pickup_lift"] = True

        xy_err = float(np.linalg.norm(red[:2] - base[:2]))
        dz = float(red[2] - base[2])
        vel_rest = (
            float(np.linalg.norm(red[7:10])) < 0.015
            and float(np.linalg.norm(red[10:13])) < 0.15
            and float(np.linalg.norm(base[7:10])) < 0.015
            and float(np.linalg.norm(base[10:13])) < 0.15
        )
        stacked_now = (
            self.flags["left_pickup_lift"]
            and no_pads_red
            and xy_err <= self.spec.stack_xy_tol_m
            and self.spec.stack_dz_min_m <= dz <= self.spec.stack_dz_max_m
            and _quat_wxyz_tilt_deg(red[3:7]) <= self.spec.top_max_tilt_deg
            and 0.30 <= red_base_n <= 0.75
            and red_table_n < self.spec.contact_N
            and 0.80 <= base_table_n <= 1.60
            and vel_rest
        )
        self.dwell["stack"] = self.dwell["stack"] + dt if stacked_now else 0.0
        self.max_dwell_s["stack"] = max(self.max_dwell_s["stack"], self.dwell["stack"])
        if self.dwell["stack"] + 1e-9 >= self.spec.settle_hold_s:
            self.flags["stacked_on_base"] = True

        arms_home = float(np.degrees(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))) < self.spec.home_tol_deg
        retreat_now = self.flags["stacked_on_base"] and stacked_now and arms_home
        self.dwell["retreat"] = self.dwell["retreat"] + dt if retreat_now else 0.0
        self.max_dwell_s["retreat"] = max(self.max_dwell_s["retreat"], self.dwell["retreat"])
        if self.dwell["retreat"] + 1e-9 >= self.spec.retreat_hold_s:
            self.flags["retreat_home_settled"] = True

        if self.elapsed_s >= self.spec.timeout_s and not self.success:
            self._fail("timeout")

    def summary(self) -> dict[str, Any]:
        return {
            "reset_verified": bool(self.reset_verified),
            "terminal_phase": self.phase,
            "elapsed_s": float(self.elapsed_s),
            "max_lift_dwell_s": float(self.max_dwell_s["lift"]),
            "max_stack_dwell_s": float(self.max_dwell_s["stack"]),
            "max_retreat_dwell_s": float(self.max_dwell_s["retreat"]),
            "max_right_drift_deg": float(self.max_right_drift_deg),
            "max_base_drift_m": float(self.max_base_drift_m),
            "min_wrist_cam_clearance_m": (
                float(self.min_wrist_cam_clearance_m) if np.isfinite(self.min_wrist_cam_clearance_m) else None
            ),
            "camera_clearance_verified": bool(
                np.isfinite(self.min_wrist_cam_clearance_m)
                and self.min_wrist_cam_clearance_m >= self.spec.wrist_cam_clearance_m
            ),
            "max_tcp_tracking_mm": self.max_tcp_tracking_mm.tolist(),
            "collision_violations": int(self.collision_violations),
        }


# ---------------------------------------------------------------------------
# Simultaneous Bimanual Cube Sorting Evaluator (bimanual_cube_sort_v1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BimanualCubeSortEvalSpec:
    physics_dt: float = 1.0 / 60.0
    contact_N: float = 0.05
    lift_hold_s: float = 0.5
    settle_hold_s: float = 0.5
    retreat_hold_s: float = 1.0
    lift_min_z_m: float = 0.060
    pad_half_xy_m: float = 0.050
    sorted_z_min_m: float = 0.022
    sorted_z_max_m: float = 0.032
    cube_max_tilt_deg: float = 15.0
    home_tol_deg: float = STRICT_HOME_TOL_DEG
    effort_limit_Nm: float = STRICT_EFFORT_LIMIT_NM
    speed_limit_rad_s: float = STRICT_SPEED_LIMIT_RAD_S
    wrist_cam_clearance_m: float = STRICT_WRIST_CAM_CLEARANCE_M
    timeout_s: float = 120.0


class BimanualCubeSortTaskEvaluator:
    """Strict 60 Hz evaluator for ``bimanual_cube_sort_v1`` (simultaneous dual-arm sorting)."""

    REQUIRED_OBJECTS: tuple[str, ...] = ("RedCubeLeft", "BlueCubeRight")

    def __init__(
        self,
        limits: Sequence[Sequence[float]] | np.ndarray,
        adjacent: Any,
        *,
        spec: BimanualCubeSortEvalSpec = BimanualCubeSortEvalSpec(),
        home_pose_preset: str = "folded_home_v1",
    ) -> None:
        self.limits = _normalize_limits_2x6x2(limits)
        self.adjacent = set(adjacent)
        self.spec = spec
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.reset_state()

    def reset_state(self) -> None:
        self.reset_verified = False
        self.flags: dict[str, bool] = {
            "left_lifted": False,
            "right_lifted": False,
            "both_sorted_settled": False,
            "both_arms_home_settled": False,
        }
        self.dwell: dict[str, float] = {"left_lift": 0.0, "right_lift": 0.0, "sorted": 0.0, "retreat": 0.0}
        self.max_dwell_s: dict[str, float] = {"left_lift": 0.0, "right_lift": 0.0, "sorted": 0.0, "retreat": 0.0}
        self.failure: str | None = None
        self.start_t_s = 0.0
        self.last_t_s: float | None = None
        self.elapsed_s = 0.0
        self.max_speed = 0.0
        self.max_effort = 0.0
        self.min_wrist_cam_clearance_m = float("inf")
        self.max_tcp_tracking_mm = np.zeros(2, dtype=np.float64)
        self.collision_violations = 0
        self.left_pad_xy: np.ndarray | None = None
        self.right_pad_xy: np.ndarray | None = None
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    @property
    def phase(self) -> str:
        if self.flags["both_arms_home_settled"]:
            return "sort_home_settled"
        if self.flags["both_sorted_settled"]:
            return "sorted_settled"
        if self.flags["left_lifted"] or self.flags["right_lifted"]:
            return "lifting"
        return "approach"

    @property
    def success(self) -> bool:
        return bool(self.reset_verified and self.failure is None and all(self.flags.values()))

    def reset(
        self,
        frame: MultiObjectFrame,
        expected_left_xy: Sequence[float],
        expected_right_xy: Sequence[float],
        left_pad_xy: Sequence[float],
        right_pad_xy: Sequence[float],
        *,
        expected_left_quat_wxyz: Sequence[float] | None = None,
        expected_right_quat_wxyz: Sequence[float] | None = None,
    ) -> None:
        try:
            frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
            lc = frame.objects["RedCubeLeft"]
            rc = frame.objects["BlueCubeRight"]
            el = np.asarray(expected_left_xy, dtype=np.float64)
            er = np.asarray(expected_right_xy, dtype=np.float64)
            lp = np.asarray(left_pad_xy, dtype=np.float64)
            rp = np.asarray(right_pad_xy, dtype=np.float64)
            if el.shape != (2,) or er.shape != (2,) or lp.shape != (2,) or rp.shape != (2,):
                raise ValueError("Expected (2,) coordinates for cubes and target pads")
            if float(frame.t_s) < 0.0:
                raise ValueError("negative_frame_timestamp")
        except ValueError as exc:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"BimanualCubeSort reset prerequisite failed: {exc}") from exc

        l_err = float(np.linalg.norm(lc[:3] - np.r_[el, 0.020]))
        r_err = float(np.linalg.norm(rc[:3] - np.r_[er, 0.020]))
        l_tilt_deg = _quat_wxyz_tilt_deg(lc[3:7])
        r_tilt_deg = _quat_wxyz_tilt_deg(rc[3:7])
        l_ang_err = (
            _quat_wxyz_err_deg(lc[3:7], np.asarray(expected_left_quat_wxyz, dtype=np.float64))
            if expected_left_quat_wxyz is not None
            else l_tilt_deg
        )
        r_ang_err = (
            _quat_wxyz_err_deg(rc[3:7], np.asarray(expected_right_quat_wxyz, dtype=np.float64))
            if expected_right_quat_wxyz is not None
            else r_tilt_deg
        )
        home_err_rad = float(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))
        l_tbl = _pair_force(frame.pair_forces, "RedCubeLeft", "Table")
        r_tbl = _pair_force(frame.pair_forces, "BlueCubeRight", "Table")
        l_pad_init = _pair_force(frame.pair_forces, "RedCubeLeft", "LeftTargetPad")
        r_pad_init = _pair_force(frame.pair_forces, "BlueCubeRight", "RightTargetPad")
        l_wrong_pad_init = _pair_force(frame.pair_forces, "RedCubeLeft", "RightTargetPad")
        r_wrong_pad_init = _pair_force(frame.pair_forces, "BlueCubeRight", "LeftTargetPad")
        lr_cube_init = _pair_force(frame.pair_forces, "RedCubeLeft", "BlueCubeRight")
        max_gripper_pad = max(float(np.max(frame.object_pad_forces[k])) for k in self.REQUIRED_OBJECTS)
        min_cam_clr_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))

        metrics = {
            "left_pos_err_mm": l_err * 1000.0,
            "right_pos_err_mm": r_err * 1000.0,
            "left_tilt_deg": l_tilt_deg,
            "right_tilt_deg": r_tilt_deg,
            "left_ang_err_deg": l_ang_err,
            "right_ang_err_deg": r_ang_err,
            "home_err_deg": float(np.degrees(home_err_rad)),
            "left_table_n": l_tbl,
            "right_table_n": r_tbl,
            "lr_cube_n": lr_cube_init,
            "l_wrong_pad_n": l_wrong_pad_init,
            "r_wrong_pad_n": r_wrong_pad_init,
            "max_gripper_pad_n": max_gripper_pad,
            "min_wrist_cam_clearance_m": min_cam_clr_m,
        }
        if (
            l_err > 0.002
            or r_err > 0.002
            or l_tilt_deg > 1.0
            or r_tilt_deg > 1.0
            or l_ang_err > 1.0
            or r_ang_err > 1.0
            or home_err_rad > np.deg2rad(1.0)
            or float(np.max(np.abs(frame.qd))) > 0.025
            or float(np.linalg.norm(lc[7:10])) > 0.025
            or float(np.linalg.norm(rc[7:10])) > 0.025
            or float(np.linalg.norm(lc[10:13])) > 0.1
            or float(np.linalg.norm(rc[10:13])) > 0.1
            or max_gripper_pad >= self.spec.contact_N
            or l_pad_init >= self.spec.contact_N
            or r_pad_init >= self.spec.contact_N
            or l_wrong_pad_init >= self.spec.contact_N
            or r_wrong_pad_init >= self.spec.contact_N
            or lr_cube_init >= self.spec.contact_N
            or min_cam_clr_m < self.spec.wrist_cam_clearance_m
            or not (0.30 < l_tbl < 0.70)
            or not (0.30 < r_tbl < 0.70)
        ):
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"BimanualCubeSort reset check failed: {metrics}")

        self.reset_state()
        self.reset_metrics = metrics
        self.left_pad_xy = lp.copy()
        self.right_pad_xy = rp.copy()
        self.start_t_s = float(frame.t_s)
        self.last_t_s = float(frame.t_s)
        self.min_wrist_cam_clearance_m = min_cam_clr_m
        self.reset_verified = True

    def update(self, frame: MultiObjectFrame) -> None:
        if self.failure is not None:
            return
        if not self.reset_verified or self.left_pad_xy is None or self.right_pad_xy is None or self.last_t_s is None:
            self._fail("reset_required")
            return
        try:
            frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
        except ValueError as exc:
            self._fail(str(exc))
            return

        obs_dt = float(frame.t_s) - float(self.last_t_s)
        if obs_dt <= 0.0 or abs(obs_dt - self.spec.physics_dt) > 1e-3:
            self._fail("invalid_frame_timestamp")
            return
        dt = obs_dt
        self.last_t_s = float(frame.t_s)
        self.elapsed_s = float(frame.t_s) - float(self.start_t_s)
        cam_clr_min = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        self.min_wrist_cam_clearance_m = min(self.min_wrist_cam_clearance_m, cam_clr_min)
        self.max_tcp_tracking_mm = np.maximum(
            self.max_tcp_tracking_mm,
            np.linalg.norm(frame.tcp[:, :3, 3] - frame.desired_tcp[:, :3, 3], axis=1) * 1000.0,
        )
        if cam_clr_min < self.spec.wrist_cam_clearance_m:
            self._fail("wrist_camera_clearance_clip")
            return
        self.max_speed = max(self.max_speed, float(np.abs(frame.qd).max()))
        self.max_effort = max(self.max_effort, float(np.abs(frame.effort).max()))
        if self.max_speed > self.spec.speed_limit_rad_s + 0.05 or self.max_effort > self.spec.effort_limit_Nm + 0.05:
            self._fail("actuator_limit")
            return
        if np.any(frame.q < self.limits[:, :, 0] - 0.001) or np.any(frame.q > self.limits[:, :, 1] + 0.001):
            self._fail("joint_position_limit")
            return

        # Allowed contacts: */base:Table, same-arm adjacent, left/{gripper,jaw}:RedCubeLeft, right/{gripper,jaw}:BlueCubeRight.
        # Forbidden non-robot contacts: cube-cube and wrong-pad contacts (checked in BOTH pair_forces and contacts).
        forbidden_non_robot_pairs = (
            ("RedCubeLeft", "BlueCubeRight"),
            ("RedCubeLeft", "RightTargetPad"),
            ("BlueCubeRight", "LeftTargetPad"),
        )
        for pa, pb in forbidden_non_robot_pairs:
            if _pair_force(frame.pair_forces, pa, pb) >= self.spec.contact_N:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{pa}:{pb}")
                return
        forbidden_set = {frozenset(p) for p in forbidden_non_robot_pairs}
        for src, dst, force in frame.contacts:
            if force < self.spec.contact_N or src == dst:
                continue
            if "/" not in src and "/" not in dst:
                if frozenset((src, dst)) in forbidden_set:
                    self.collision_violations += 1
                    pair_lbl = f"{src}:{dst}" if src < dst else f"{dst}:{src}"
                    if frozenset((src, dst)) == frozenset(("RedCubeLeft", "BlueCubeRight")):
                        pair_lbl = "RedCubeLeft:BlueCubeRight"
                    elif frozenset((src, dst)) == frozenset(("RedCubeLeft", "RightTargetPad")):
                        pair_lbl = "RedCubeLeft:RightTargetPad"
                    else:
                        pair_lbl = "BlueCubeRight:LeftTargetPad"
                    self._fail(f"forbidden_contact:{pair_lbl}")
                    return
                continue
            if "/" not in src and "/" in dst:
                src, dst = dst, src
            side, body = src.split("/", 1)
            allowed = dst == "Table" and body == "base"
            if "/" in dst:
                other_side, other_body = dst.split("/", 1)
                allowed |= side == other_side and frozenset((body, other_body)) in self.adjacent
            if side == "left" and dst == "RedCubeLeft" and body in ("gripper", "jaw"):
                allowed = True
            if side == "right" and dst == "BlueCubeRight" and body in ("gripper", "jaw"):
                allowed = True
            if not allowed:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{src}:{dst}")
                return

        lc = frame.objects["RedCubeLeft"]
        rc = frame.objects["BlueCubeRight"]
        if float(lc[2]) < -0.02 or float(rc[2]) < -0.02:
            self._fail("object_fell_off_table")
            return

        l_pads = frame.object_pad_forces["RedCubeLeft"]
        r_pads = frame.object_pad_forces["BlueCubeRight"]
        l_supp = float(np.min(l_pads[0])) >= self.spec.contact_N
        r_supp = float(np.min(r_pads[1])) >= self.spec.contact_N
        no_pads = float(np.max(l_pads)) < self.spec.contact_N and float(np.max(r_pads)) < self.spec.contact_N

        l_lift_now = float(lc[2]) >= self.spec.lift_min_z_m and l_supp
        r_lift_now = float(rc[2]) >= self.spec.lift_min_z_m and r_supp
        self.dwell["left_lift"] = self.dwell["left_lift"] + dt if l_lift_now else 0.0
        self.dwell["right_lift"] = self.dwell["right_lift"] + dt if r_lift_now else 0.0
        self.max_dwell_s["left_lift"] = max(self.max_dwell_s["left_lift"], self.dwell["left_lift"])
        self.max_dwell_s["right_lift"] = max(self.max_dwell_s["right_lift"], self.dwell["right_lift"])
        if self.dwell["left_lift"] + 1e-9 >= self.spec.lift_hold_s:
            self.flags["left_lifted"] = True
        if self.dwell["right_lift"] + 1e-9 >= self.spec.lift_hold_s:
            self.flags["right_lifted"] = True

        l_on_pad_n = _pair_force(frame.pair_forces, "RedCubeLeft", "LeftTargetPad")
        r_on_pad_n = _pair_force(frame.pair_forces, "BlueCubeRight", "RightTargetPad")
        l_tbl_n = _pair_force(frame.pair_forces, "RedCubeLeft", "Table")
        r_tbl_n = _pair_force(frame.pair_forces, "BlueCubeRight", "Table")

        l_in = (
            bool(np.all(np.abs(lc[:2] - self.left_pad_xy) <= self.spec.pad_half_xy_m))
            and self.spec.sorted_z_min_m <= float(lc[2]) <= self.spec.sorted_z_max_m
            and _quat_wxyz_tilt_deg(lc[3:7]) <= self.spec.cube_max_tilt_deg
            and 0.30 <= l_on_pad_n <= 0.75
            and l_tbl_n < self.spec.contact_N
        )
        r_in = (
            bool(np.all(np.abs(rc[:2] - self.right_pad_xy) <= self.spec.pad_half_xy_m))
            and self.spec.sorted_z_min_m <= float(rc[2]) <= self.spec.sorted_z_max_m
            and _quat_wxyz_tilt_deg(rc[3:7]) <= self.spec.cube_max_tilt_deg
            and 0.30 <= r_on_pad_n <= 0.75
            and r_tbl_n < self.spec.contact_N
        )
        vel_rest = (
            float(np.linalg.norm(lc[7:10])) < 0.015
            and float(np.linalg.norm(lc[10:13])) < 0.15
            and float(np.linalg.norm(rc[7:10])) < 0.015
            and float(np.linalg.norm(rc[10:13])) < 0.15
        )
        sorted_now = self.flags["left_lifted"] and self.flags["right_lifted"] and no_pads and l_in and r_in and vel_rest
        self.dwell["sorted"] = self.dwell["sorted"] + dt if sorted_now else 0.0
        self.max_dwell_s["sorted"] = max(self.max_dwell_s["sorted"], self.dwell["sorted"])
        if self.dwell["sorted"] + 1e-9 >= self.spec.settle_hold_s:
            self.flags["both_sorted_settled"] = True

        arms_home = float(np.degrees(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))) < self.spec.home_tol_deg
        retreat_now = self.flags["both_sorted_settled"] and sorted_now and arms_home
        self.dwell["retreat"] = self.dwell["retreat"] + dt if retreat_now else 0.0
        self.max_dwell_s["retreat"] = max(self.max_dwell_s["retreat"], self.dwell["retreat"])
        if self.dwell["retreat"] + 1e-9 >= self.spec.retreat_hold_s:
            self.flags["both_arms_home_settled"] = True

        if self.elapsed_s >= self.spec.timeout_s and not self.success:
            self._fail("timeout")

    def summary(self) -> dict[str, Any]:
        return {
            "reset_verified": bool(self.reset_verified),
            "terminal_phase": self.phase,
            "elapsed_s": float(self.elapsed_s),
            "max_left_lift_dwell_s": float(self.max_dwell_s["left_lift"]),
            "max_right_lift_dwell_s": float(self.max_dwell_s["right_lift"]),
            "max_sorted_dwell_s": float(self.max_dwell_s["sorted"]),
            "max_retreat_dwell_s": float(self.max_dwell_s["retreat"]),
            "min_wrist_cam_clearance_m": (
                float(self.min_wrist_cam_clearance_m) if np.isfinite(self.min_wrist_cam_clearance_m) else None
            ),
            "camera_clearance_verified": bool(
                np.isfinite(self.min_wrist_cam_clearance_m)
                and self.min_wrist_cam_clearance_m >= self.spec.wrist_cam_clearance_m
            ),
            "max_tcp_tracking_mm": self.max_tcp_tracking_mm.tolist(),
            "collision_violations": int(self.collision_violations),
        }


# ---------------------------------------------------------------------------
# Cooperative Two-Phase Two-Cube Stack Evaluator (cooperative_stack_native_v0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CooperativeStackEvalSpec:
    physics_dt: float = 1.0 / 60.0
    contact_N: float = 0.05
    lift_hold_s: float = 0.5
    settle_hold_s: float = 0.5
    handoff_home_hold_s: float = 1.0
    retreat_hold_s: float = 1.0
    lift_min_z_m: float = 0.060
    base_target_xy_tol_m: float = 0.025
    base_z_min_m: float = 0.017
    base_z_max_m: float = 0.023
    base_max_tilt_deg: float = 15.0
    red_phase1_max_xy_drift_m: float = 0.025
    red_phase1_max_tilt_deg: float = 15.0
    base_phase2_max_xy_drift_m: float = 0.025
    stack_xy_tol_m: float = 0.018
    stack_dz_min_m: float = 0.036
    stack_dz_max_m: float = 0.045
    top_max_tilt_deg: float = 15.0
    home_tol_deg: float = STRICT_HOME_TOL_DEG
    effort_limit_Nm: float = STRICT_EFFORT_LIMIT_NM
    speed_limit_rad_s: float = STRICT_SPEED_LIMIT_RAD_S
    wrist_cam_clearance_m: float = STRICT_WRIST_CAM_CLEARANCE_M
    timeout_s: float = 150.0


class CooperativeStackTaskEvaluator:
    """Strict 60 Hz two-phase evaluator for ``cooperative_stack_native_v0``.

    Phase 1 (right arm active, left strictly parked): right lifts ``BlueBaseBlock``,
    places near ``requested_target_xy``, settles >= 0.5 s, and returns folded home >= 1.0 s
    to emit immutable ``measured_base_handoff`` (``MeasuredBaseSettleState``).

    Phase 2 (left arm active, right strictly parked): left lifts ``RedCube``,
    stacks onto measured ``BlueBaseBlock``, settles >= 0.5 s, and retreats home >= 1.0 s.
    """

    REQUIRED_OBJECTS: tuple[str, ...] = ("RedCube", "BlueBaseBlock")

    def __init__(
        self,
        limits: Sequence[Sequence[float]] | np.ndarray,
        adjacent: Any,
        *,
        spec: CooperativeStackEvalSpec = CooperativeStackEvalSpec(),
        home_pose_preset: str = "folded_home_v1",
    ) -> None:
        self.limits = _normalize_limits_2x6x2(limits)
        self.adjacent = set(adjacent)
        self.spec = spec
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.reset_state()

    def reset_state(self) -> None:
        self.reset_verified = False
        self.flags: dict[str, bool] = {
            "right_base_lifted": False,
            "right_base_placed_settled": False,
            "right_home_handoff": False,
            "left_top_lifted": False,
            "cooperative_stacked_settled": False,
            "cooperative_stack_home_settled": False,
            "phase_turn_taking_preserved": True,
        }
        self.dwell: dict[str, float] = {
            "right_lift": 0.0,
            "right_place": 0.0,
            "right_home_handoff": 0.0,
            "left_lift": 0.0,
            "stack": 0.0,
            "retreat": 0.0,
        }
        self.max_dwell_s: dict[str, float] = dict(self.dwell)
        self.failure: str | None = None
        self.start_t_s = 0.0
        self.last_t_s: float | None = None
        self.elapsed_s = 0.0
        self.max_speed = 0.0
        self.max_effort = 0.0
        self.max_left_phase1_drift_deg = 0.0
        self.max_right_phase2_drift_deg = 0.0
        self.max_base_phase2_drift_m = 0.0
        self.max_base_z_m: float = float("-inf")
        self.max_right_pad_force_n: float = 0.0
        self.min_wrist_cam_clearance_m = float("inf")
        self.max_tcp_tracking_mm = np.zeros(2, dtype=np.float64)
        self.collision_violations = 0
        self.initial_red_xy: np.ndarray | None = None
        self.requested_target_xy: np.ndarray | None = None
        self.latched_base_handoff: Any = None
        self.measured_base_handoff: Any = None
        self.replan_boundary_tick: int | None = None
        self.replan_boundary_frame_snapshot: dict[str, Any] | None = None
        self.latch_to_replan_drift: dict[str, float] | None = None
        self.phase2_tape_12d_f64: np.ndarray | None = None
        self.phase2_replan_info: dict[str, Any] | None = None
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    @property
    def phase(self) -> str:
        if self.flags["cooperative_stack_home_settled"]:
            return "cooperative_stack_home_settled"
        if self.flags["cooperative_stacked_settled"]:
            return "cooperative_stacked_settled"
        if self.flags["left_top_lifted"]:
            return "left_top_lifted"
        if self.flags["right_home_handoff"]:
            return "right_home_handoff"
        if self.flags["right_base_placed_settled"]:
            return "right_base_placed_settled"
        if self.flags["right_base_lifted"]:
            return "right_base_lifted"
        return "approach_right"

    @property
    def success(self) -> bool:
        return bool(
            self.reset_verified
            and self.failure is None
            and self.measured_base_handoff is not None
            and all(self.flags.values())
        )

    def revalidate_measured_base_at_replan_boundary(
        self,
        frame: MultiObjectFrame,
        *,
        boundary_tick: int,
    ) -> Any:
        """Revalidate live settled base pose, contacts, velocity, and arms at the exact replan boundary."""
        from bimanual_so101.factory.tasks.cooperative_stack_native import (
            MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG,
            MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M,
            MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M,
            MeasuredBaseSettleState,
        )

        if not self.reset_verified or self.failure is not None:
            raise ValueError(f"Cannot revalidate replan boundary (reset_verified={self.reset_verified}, failure={self.failure!r})")
        if (
            self.flags.get("right_home_handoff") is not True
            or self.latched_base_handoff is None
            or self.requested_target_xy is None
            or self.initial_red_xy is None
            or self.last_t_s is None
        ):
            raise ValueError("Cannot revalidate replan boundary before right_home_handoff is latched")
        if type(boundary_tick) is not int or boundary_tick <= 0:
            raise ValueError(f"boundary_tick must be strict positive int, got {boundary_tick!r}")

        frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)

        t_now = float(frame.t_s)
        if t_now < float(self.latched_base_handoff.t_s) - 1e-6:
            raise ValueError(
                f"replan_boundary_stale_timestamp: t_s={t_now:.6f} < latched={float(self.latched_base_handoff.t_s):.6f}"
            )
        if t_now < float(self.last_t_s) - 1e-4 or (t_now - float(self.last_t_s)) > self.spec.physics_dt + 1e-4:
            raise ValueError(
                f"replan_boundary_timestamp_gap: t_s={t_now:.6f}, last_t_s={float(self.last_t_s):.6f}"
            )

        min_cam_clr_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        if min_cam_clr_m < self.spec.wrist_cam_clearance_m:
            raise ValueError(
                f"replan_boundary_wrist_camera_clearance_clip: {min_cam_clr_m:.5f} < {self.spec.wrist_cam_clearance_m}"
            )
        if (
            float(np.abs(frame.qd).max()) > self.spec.speed_limit_rad_s + 0.05
            or float(np.abs(frame.effort).max()) > self.spec.effort_limit_Nm + 0.05
        ):
            raise ValueError("replan_boundary_actuator_limit")
        if np.any(frame.q < self.limits[:, :, 0] - 0.001) or np.any(frame.q > self.limits[:, :, 1] + 0.001):
            raise ValueError("replan_boundary_joint_position_limit")

        # Both arms must stay strictly parked home; only */base:Table and same-arm adjacent contacts allowed.
        for src, dst, force in frame.contacts:
            if force < self.spec.contact_N or src == dst:
                continue
            if "/" not in src and "/" in dst:
                src, dst = dst, src
            if "/" not in src:
                continue
            side, body = src.split("/", 1)
            allowed = dst == "Table" and body == "base"
            if "/" in dst:
                other_side, other_body = dst.split("/", 1)
                allowed |= side == other_side and frozenset((body, other_body)) in self.adjacent
            if not allowed:
                raise ValueError(f"replan_boundary_forbidden_contact:{src}:{dst}")

        left_err_deg = float(np.degrees(np.max(np.abs(frame.q[0, :5] - self.home_q_2x5[0]))))
        right_err_deg = float(np.degrees(np.max(np.abs(frame.q[1, :5] - self.home_q_2x5[1]))))
        if left_err_deg >= self.spec.home_tol_deg or right_err_deg >= self.spec.home_tol_deg:
            raise ValueError(
                f"replan_boundary_arms_not_home: left={left_err_deg:.3f} deg, right={right_err_deg:.3f} deg"
            )

        red = np.asarray(frame.objects["RedCube"], dtype=np.float64)
        base = np.asarray(frame.objects["BlueBaseBlock"], dtype=np.float64)
        red_pads = np.asarray(frame.object_pad_forces["RedCube"], dtype=np.float64)
        base_pads = np.asarray(frame.object_pad_forces["BlueBaseBlock"], dtype=np.float64)
        max_red_pad_n = float(np.max(red_pads))
        max_base_pad_n = float(np.max(base_pads))
        red_base_n = _pair_force(frame.pair_forces, "RedCube", "BlueBaseBlock")
        red_table_n = _pair_force(frame.pair_forces, "RedCube", "Table")
        base_table_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        if red_base_n >= self.spec.contact_N:
            raise ValueError(f"replan_boundary_red_base_contact: {red_base_n:.4f} N")
        if max_base_pad_n >= self.spec.contact_N or max_red_pad_n >= self.spec.contact_N:
            raise ValueError(
                f"replan_boundary_pad_contact: base_pad={max_base_pad_n:.4f} N, red_pad={max_red_pad_n:.4f} N"
            )
        if not (0.30 < red_table_n < 0.70):
            raise ValueError(f"replan_boundary_red_table_force_out_of_range: {red_table_n:.4f} N")
        if (
            float(np.linalg.norm(red[:2] - self.initial_red_xy)) > self.spec.red_phase1_max_xy_drift_m
            or _quat_wxyz_tilt_deg(red[3:7]) > self.spec.red_phase1_max_tilt_deg
            or float(np.linalg.norm(red[7:10])) >= 0.015
            or float(np.linalg.norm(red[10:13])) >= 0.15
        ):
            raise ValueError("replan_boundary_red_cube_disturbed_or_moving")

        q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in base[3:7]))
        fresh_mb = MeasuredBaseSettleState(
            source="measured_physics_state",
            t_s=t_now,
            base_pose_xyzw=(float(base[0]), float(base[1]), float(base[2]), *q_xyzw),
            base_lin_vel_mps=(float(base[7]), float(base[8]), float(base[9])),
            base_ang_vel_rad_s=(float(base[10]), float(base[11]), float(base[12])),
            base_table_force_n=float(base_table_n),
            max_gripper_pad_force_n=float(max_base_pad_n),
            settle_dwell_s=float(self.max_dwell_s["right_place"]),
            right_home_dwell_s=float(self.max_dwell_s["right_home_handoff"]),
            right_home_max_err_deg=float(right_err_deg),
            left_parked_max_drift_deg=float(max(self.max_left_phase1_drift_deg, left_err_deg)),
            requested_target_xy_usd=(float(self.requested_target_xy[0]), float(self.requested_target_xy[1])),
        )
        fresh_mb.validate()

        latched = self.latched_base_handoff
        xy_drift_m = float(
            np.linalg.norm(
                np.asarray(fresh_mb.base_pose_xyzw[:2], dtype=np.float64)
                - np.asarray(latched.base_pose_xyzw[:2], dtype=np.float64)
            )
        )
        z_drift_m = abs(float(fresh_mb.base_pose_xyzw[2]) - float(latched.base_pose_xyzw[2]))
        ang_drift_deg = _quat_wxyz_err_deg(
            np.asarray(base[3:7], dtype=np.float64),
            np.asarray(xyzw_to_wxyz(tuple(float(v) for v in latched.base_pose_xyzw[3:7])), dtype=np.float64),
        )
        if (
            xy_drift_m > MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M
            or z_drift_m > MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M
            or ang_drift_deg > MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG
        ):
            raise ValueError(
                f"stale_measured_base_handoff_drifted_before_replan: "
                f"xy={xy_drift_m * 1000.0:.3f}mm (max {MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M * 1000.0:.1f}mm), "
                f"z={z_drift_m * 1000.0:.3f}mm (max {MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M * 1000.0:.1f}mm), "
                f"ang={ang_drift_deg:.3f}deg (max {MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG:.1f}deg)"
            )

        self.measured_base_handoff = fresh_mb
        self.replan_boundary_tick = int(boundary_tick)
        self.latch_to_replan_drift = {
            "xy_m": xy_drift_m,
            "z_m": z_drift_m,
            "ang_deg": ang_drift_deg,
        }
        red_xyzw = wxyz_to_xyzw(tuple(float(v) for v in red[3:7]))
        self.replan_boundary_frame_snapshot = {
            "t_s": t_now,
            "base_state_xyzw": np.array(
                [*fresh_mb.base_pose_xyzw, *fresh_mb.base_lin_vel_mps, *fresh_mb.base_ang_vel_rad_s],
                dtype=np.float64,
            ),
            "red_state_xyzw": np.array(
                [float(red[0]), float(red[1]), float(red[2]), *red_xyzw, *(float(v) for v in red[7:13])],
                dtype=np.float64,
            ),
            "q_12": np.asarray(frame.q, dtype=np.float64).reshape(12).copy(),
            "forces": np.array(
                [float(base_table_n), float(max_base_pad_n), float(red_base_n), float(min_cam_clr_m)],
                dtype=np.float64,
            ),
        }
        return fresh_mb

    def record_phase2_replan(self, replan_result: Any, *, boundary_tick: int | None = None) -> None:
        """Attach validated online Phase-2 replan provenance and exact float64 tape onto evaluator summary."""
        from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256

        if getattr(replan_result, "used_measured_pose", None) is not True:
            raise ValueError("record_phase2_replan requires used_measured_pose=True")
        if getattr(replan_result, "replan_from_measured_base", None) is not True:
            raise ValueError("record_phase2_replan requires replan_from_measured_base=True")
        tape_f64 = np.ascontiguousarray(getattr(replan_result, "phase2_tape_12d"), dtype=np.float64)
        actual_sha = compute_phase2_tape_sha256(tape_f64)
        claimed_sha = str(getattr(replan_result, "phase2_motion_sha256", ""))
        if claimed_sha != actual_sha:
            raise ValueError(
                f"record_phase2_replan phase2_motion_sha256 mismatch: claimed {claimed_sha!r} != actual {actual_sha!r}"
            )
        if boundary_tick is not None:
            if type(boundary_tick) is not int or boundary_tick <= 0:
                raise ValueError(f"record_phase2_replan boundary_tick must be strict positive int, got {boundary_tick!r}")
            if self.replan_boundary_tick is not None and int(boundary_tick) != int(self.replan_boundary_tick):
                raise ValueError(
                    f"record_phase2_replan boundary_tick {boundary_tick} != revalidated {self.replan_boundary_tick}"
                )
            bt = int(boundary_tick)
        else:
            bt = self.replan_boundary_tick
        if type(bt) is not int or bt <= 0:
            raise ValueError("record_phase2_replan requires positive int replan_boundary_tick")
        self.replan_boundary_tick = bt
        self.phase2_tape_12d_f64 = tape_f64.copy()
        rep = dict(getattr(replan_result, "clearance_report", None) or {})
        self.phase2_replan_info = {
            "replan_triggered": True,
            "replan_from_measured_base": True,
            "used_measured_pose": True,
            "replan_boundary_tick": bt,
            "replan_boundary_revalidated": bool(self.replan_boundary_frame_snapshot is not None),
            "phase2_motion_sha256": actual_sha,
            "phase2_ticks": int(tape_f64.shape[0]),
            "phase2_tape_dtype": "float64",
            "stack_xy_error_mm": float(rep.get("stack_xy_error_mm", 0.0)),
            "stack_z_error_mm": float(rep.get("stack_z_error_mm", 0.0)),
            "latch_to_replan_drift": dict(self.latch_to_replan_drift) if self.latch_to_replan_drift is not None else None,
        }

    def reset(
        self,
        frame: MultiObjectFrame,
        expected_red_xy: Sequence[float],
        expected_base_xy: Sequence[float],
        requested_target_xy: Sequence[float],
        *,
        expected_red_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        expected_base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        try:
            frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
            red = np.asarray(frame.objects["RedCube"], dtype=np.float64)
            base = np.asarray(frame.objects["BlueBaseBlock"], dtype=np.float64)
            r_xy_exp = np.asarray(expected_red_xy, dtype=np.float64)
            b_xy_exp = np.asarray(expected_base_xy, dtype=np.float64)
            tgt_xy = np.asarray(requested_target_xy, dtype=np.float64)
            if r_xy_exp.shape != (2,) or b_xy_exp.shape != (2,) or tgt_xy.shape != (2,):
                raise ValueError("expected_red_xy, expected_base_xy, and requested_target_xy must have shape (2,)")
            if not np.isfinite(tgt_xy).all():
                raise ValueError("requested_target_xy must be finite")
            if float(frame.t_s) < 0.0:
                raise ValueError("negative_frame_timestamp")
        except ValueError as exc:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"CooperativeStack reset prerequisite failed: {exc}") from exc

        red_pos_err = float(np.linalg.norm(red[:3] - np.r_[r_xy_exp, 0.020]))
        base_pos_err = float(np.linalg.norm(base[:3] - np.r_[b_xy_exp, 0.020]))
        red_ang_err = _quat_wxyz_err_deg(red[3:7], np.asarray(expected_red_quat_wxyz, dtype=np.float64))
        base_ang_err = _quat_wxyz_err_deg(base[3:7], np.asarray(expected_base_quat_wxyz, dtype=np.float64))
        home_err_rad = float(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))
        red_table_n = _pair_force(frame.pair_forces, "RedCube", "Table")
        base_table_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        red_base_n = _pair_force(frame.pair_forces, "RedCube", "BlueBaseBlock")
        max_pad_n = max(float(np.max(frame.object_pad_forces[k])) for k in self.REQUIRED_OBJECTS)
        min_cam_clr_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))

        metrics = {
            "red_pos_err_mm": red_pos_err * 1000.0,
            "base_pos_err_mm": base_pos_err * 1000.0,
            "red_ang_err_deg": red_ang_err,
            "base_ang_err_deg": base_ang_err,
            "home_err_deg": float(np.degrees(home_err_rad)),
            "red_table_n": red_table_n,
            "base_table_n": base_table_n,
            "red_base_n": red_base_n,
            "max_pad_n": max_pad_n,
            "min_wrist_cam_clearance_m": min_cam_clr_m,
        }
        if (
            red_pos_err > 0.002
            or base_pos_err > 0.002
            or red_ang_err > 1.0
            or base_ang_err > 1.0
            or home_err_rad > np.deg2rad(1.0)
            or float(np.max(np.abs(frame.qd))) > 0.025
            or float(np.linalg.norm(red[7:10])) > 0.025
            or float(np.linalg.norm(base[7:10])) > 0.025
            or float(np.linalg.norm(red[10:13])) > 0.1
            or float(np.linalg.norm(base[10:13])) > 0.1
            or max_pad_n >= self.spec.contact_N
            or red_base_n >= self.spec.contact_N
            or min_cam_clr_m < self.spec.wrist_cam_clearance_m
            or not (0.30 < red_table_n < 0.70)
            or not (0.45 < base_table_n < 0.95)
        ):
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"CooperativeStack reset check failed: {metrics}")

        self.reset_state()
        self.reset_metrics = metrics
        self.initial_red_xy = red[:2].copy()
        self.requested_target_xy = tgt_xy.copy()
        self.start_t_s = float(frame.t_s)
        self.last_t_s = float(frame.t_s)
        self.min_wrist_cam_clearance_m = min_cam_clr_m
        self.reset_verified = True

    def update(self, frame: MultiObjectFrame) -> None:
        if self.failure is not None:
            return
        if not self.reset_verified or self.initial_red_xy is None or self.requested_target_xy is None or self.last_t_s is None:
            self._fail("reset_required")
            return
        try:
            frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
        except ValueError as exc:
            self._fail(str(exc))
            return

        obs_dt = float(frame.t_s) - float(self.last_t_s)
        if obs_dt <= 0.0 or abs(obs_dt - self.spec.physics_dt) > 1e-3:
            self._fail("invalid_frame_timestamp")
            return
        dt = obs_dt
        self.last_t_s = float(frame.t_s)
        self.elapsed_s = float(frame.t_s) - float(self.start_t_s)

        cam_clr_min = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        self.min_wrist_cam_clearance_m = min(self.min_wrist_cam_clearance_m, cam_clr_min)
        self.max_tcp_tracking_mm = np.maximum(
            self.max_tcp_tracking_mm,
            np.linalg.norm(frame.tcp[:, :3, 3] - frame.desired_tcp[:, :3, 3], axis=1) * 1000.0,
        )
        if cam_clr_min < self.spec.wrist_cam_clearance_m:
            self._fail("wrist_camera_clearance_clip")
            return
        self.max_speed = max(self.max_speed, float(np.abs(frame.qd).max()))
        self.max_effort = max(self.max_effort, float(np.abs(frame.effort).max()))
        if self.max_speed > self.spec.speed_limit_rad_s + 0.05 or self.max_effort > self.spec.effort_limit_Nm + 0.05:
            self._fail("actuator_limit")
            return
        if np.any(frame.q < self.limits[:, :, 0] - 0.001) or np.any(frame.q > self.limits[:, :, 1] + 0.001):
            self._fail("joint_position_limit")
            return

        in_phase2 = bool(self.flags["right_home_handoff"])
        left_drift_deg = float(np.degrees(np.max(np.abs(frame.q[0, :5] - self.home_q_2x5[0]))))
        right_drift_deg = float(np.degrees(np.max(np.abs(frame.q[1, :5] - self.home_q_2x5[1]))))
        if not in_phase2:
            self.max_left_phase1_drift_deg = max(self.max_left_phase1_drift_deg, left_drift_deg)
            if left_drift_deg >= self.spec.home_tol_deg:
                self.flags["phase_turn_taking_preserved"] = False
                self._fail("left_arm_unparked_during_phase1")
                return
        else:
            self.max_right_phase2_drift_deg = max(self.max_right_phase2_drift_deg, right_drift_deg)
            if right_drift_deg >= self.spec.home_tol_deg:
                self.flags["phase_turn_taking_preserved"] = False
                self._fail("right_arm_unparked_during_phase2")
                return

        # Phase-aware forbidden contact audit.
        for src, dst, force in frame.contacts:
            if force < self.spec.contact_N or src == dst:
                continue
            if "/" not in src and "/" in dst:
                src, dst = dst, src
            if "/" not in src:
                continue
            side, body = src.split("/", 1)
            allowed = dst == "Table" and body == "base"
            if "/" in dst:
                other_side, other_body = dst.split("/", 1)
                allowed |= side == other_side and frozenset((body, other_body)) in self.adjacent
            if not in_phase2 and dst == "BlueBaseBlock" and side == "right" and body in ("gripper", "jaw"):
                allowed = True
            if in_phase2 and dst == "RedCube" and side == "left" and body in ("gripper", "jaw"):
                allowed = True
            if not allowed:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{src}:{dst}")
                return

        red = frame.objects["RedCube"]
        base = frame.objects["BlueBaseBlock"]
        if float(red[2]) < -0.02 or float(base[2]) < -0.02:
            self._fail("object_fell_off_table")
            return

        red_pads = frame.object_pad_forces["RedCube"]
        base_pads = frame.object_pad_forces["BlueBaseBlock"]
        self.max_base_z_m = max(self.max_base_z_m, float(base[2]))
        self.max_right_pad_force_n = max(self.max_right_pad_force_n, float(np.max(base_pads[1])))
        red_base_n = _pair_force(frame.pair_forces, "RedCube", "BlueBaseBlock")
        red_table_n = _pair_force(frame.pair_forces, "RedCube", "Table")
        base_table_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        arms_home = float(np.degrees(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))) < self.spec.home_tol_deg

        if not in_phase2:
            red_drift_p1 = float(np.linalg.norm(red[:2] - self.initial_red_xy))
            if (
                red_drift_p1 > self.spec.red_phase1_max_xy_drift_m
                or _quat_wxyz_tilt_deg(red[3:7]) > self.spec.red_phase1_max_tilt_deg
            ):
                self._fail("red_cube_disturbed_phase1")
                return

            right_support_base = float(np.min(base_pads[1])) >= self.spec.contact_N
            lifted_r = float(base[2]) >= self.spec.lift_min_z_m and right_support_base
            self.dwell["right_lift"] = self.dwell["right_lift"] + dt if lifted_r else 0.0
            self.max_dwell_s["right_lift"] = max(self.max_dwell_s["right_lift"], self.dwell["right_lift"])
            if self.dwell["right_lift"] + 1e-9 >= self.spec.lift_hold_s:
                self.flags["right_base_lifted"] = True

            no_pads_base = float(np.max(base_pads)) < self.spec.contact_N
            base_rest = (
                float(np.linalg.norm(base[7:10])) < 0.015
                and float(np.linalg.norm(base[10:13])) < 0.15
            )
            base_placed_now = (
                self.flags["right_base_lifted"]
                and no_pads_base
                and float(np.linalg.norm(base[:2] - self.requested_target_xy)) <= self.spec.base_target_xy_tol_m
                and self.spec.base_z_min_m <= float(base[2]) <= self.spec.base_z_max_m
                and _quat_wxyz_tilt_deg(base[3:7]) <= self.spec.base_max_tilt_deg
                and 0.45 <= base_table_n <= 0.95
                and red_base_n < self.spec.contact_N
                and base_rest
            )
            self.dwell["right_place"] = self.dwell["right_place"] + dt if base_placed_now else 0.0
            self.max_dwell_s["right_place"] = max(self.max_dwell_s["right_place"], self.dwell["right_place"])
            if self.dwell["right_place"] + 1e-9 >= self.spec.settle_hold_s:
                self.flags["right_base_placed_settled"] = True

            handoff_now = self.flags["right_base_placed_settled"] and base_placed_now and arms_home
            self.dwell["right_home_handoff"] = self.dwell["right_home_handoff"] + dt if handoff_now else 0.0
            self.max_dwell_s["right_home_handoff"] = max(
                self.max_dwell_s["right_home_handoff"], self.dwell["right_home_handoff"]
            )
            if self.dwell["right_home_handoff"] + 1e-9 >= self.spec.handoff_home_hold_s:
                from bimanual_so101.factory.tasks.cooperative_stack_native import MeasuredBaseSettleState

                q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in base[3:7]))
                mb = MeasuredBaseSettleState(
                    source="measured_physics_state",
                    t_s=float(frame.t_s),
                    base_pose_xyzw=(float(base[0]), float(base[1]), float(base[2]), *q_xyzw),
                    base_lin_vel_mps=(float(base[7]), float(base[8]), float(base[9])),
                    base_ang_vel_rad_s=(float(base[10]), float(base[11]), float(base[12])),
                    base_table_force_n=float(base_table_n),
                    max_gripper_pad_force_n=float(np.max(base_pads)),
                    settle_dwell_s=float(self.max_dwell_s["right_place"]),
                    right_home_dwell_s=float(self.max_dwell_s["right_home_handoff"]),
                    right_home_max_err_deg=float(right_drift_deg),
                    left_parked_max_drift_deg=float(self.max_left_phase1_drift_deg),
                    requested_target_xy_usd=(float(self.requested_target_xy[0]), float(self.requested_target_xy[1])),
                )
                try:
                    mb.validate()
                except ValueError as exc:
                    self._fail(f"invalid_measured_base_handoff:{exc}")
                    return
                self.latched_base_handoff = mb
                self.measured_base_handoff = mb
                self.flags["right_home_handoff"] = True
        else:
            handoff_xy = np.asarray(self.measured_base_handoff.base_pose_xyzw[:2], dtype=np.float64)
            base_drift_p2 = float(np.linalg.norm(base[:2] - handoff_xy))
            self.max_base_phase2_drift_m = max(self.max_base_phase2_drift_m, base_drift_p2)
            if (
                base_drift_p2 > self.spec.base_phase2_max_xy_drift_m
                or _quat_wxyz_tilt_deg(base[3:7]) > self.spec.base_max_tilt_deg
            ):
                self._fail("base_block_displaced_phase2")
                return

            left_support_red = float(np.min(red_pads[0])) >= self.spec.contact_N
            lifted_l = float(red[2]) >= self.spec.lift_min_z_m and left_support_red
            self.dwell["left_lift"] = self.dwell["left_lift"] + dt if lifted_l else 0.0
            self.max_dwell_s["left_lift"] = max(self.max_dwell_s["left_lift"], self.dwell["left_lift"])
            if self.dwell["left_lift"] + 1e-9 >= self.spec.lift_hold_s:
                self.flags["left_top_lifted"] = True

            no_pads_both = (
                float(np.max(red_pads)) < self.spec.contact_N
                and float(np.max(base_pads)) < self.spec.contact_N
            )
            xy_err = float(np.linalg.norm(red[:2] - base[:2]))
            dz = float(red[2] - base[2])
            vel_rest = (
                float(np.linalg.norm(red[7:10])) < 0.015
                and float(np.linalg.norm(red[10:13])) < 0.15
                and float(np.linalg.norm(base[7:10])) < 0.015
                and float(np.linalg.norm(base[10:13])) < 0.15
            )
            stacked_now = (
                self.flags["left_top_lifted"]
                and no_pads_both
                and xy_err <= self.spec.stack_xy_tol_m
                and self.spec.stack_dz_min_m <= dz <= self.spec.stack_dz_max_m
                and _quat_wxyz_tilt_deg(red[3:7]) <= self.spec.top_max_tilt_deg
                and 0.30 <= red_base_n <= 0.75
                and red_table_n < self.spec.contact_N
                and 0.80 <= base_table_n <= 1.60
                and vel_rest
            )
            self.dwell["stack"] = self.dwell["stack"] + dt if stacked_now else 0.0
            self.max_dwell_s["stack"] = max(self.max_dwell_s["stack"], self.dwell["stack"])
            if self.dwell["stack"] + 1e-9 >= self.spec.settle_hold_s:
                self.flags["cooperative_stacked_settled"] = True

            retreat_now = self.flags["cooperative_stacked_settled"] and stacked_now and arms_home
            self.dwell["retreat"] = self.dwell["retreat"] + dt if retreat_now else 0.0
            self.max_dwell_s["retreat"] = max(self.max_dwell_s["retreat"], self.dwell["retreat"])
            if self.dwell["retreat"] + 1e-9 >= self.spec.retreat_hold_s:
                self.flags["cooperative_stack_home_settled"] = True

        if self.elapsed_s >= self.spec.timeout_s and not self.success:
            self._fail("timeout")

    def summary(self) -> dict[str, Any]:
        return {
            "reset_verified": bool(self.reset_verified),
            "terminal_phase": self.phase,
            "elapsed_s": float(self.elapsed_s),
            "max_right_lift_dwell_s": float(self.max_dwell_s["right_lift"]),
            "max_right_place_dwell_s": float(self.max_dwell_s["right_place"]),
            "max_right_home_handoff_dwell_s": float(self.max_dwell_s["right_home_handoff"]),
            "max_left_lift_dwell_s": float(self.max_dwell_s["left_lift"]),
            "max_stack_dwell_s": float(self.max_dwell_s["stack"]),
            "max_retreat_dwell_s": float(self.max_dwell_s["retreat"]),
            "max_left_phase1_drift_deg": float(self.max_left_phase1_drift_deg),
            "max_right_phase2_drift_deg": float(self.max_right_phase2_drift_deg),
            "max_base_phase2_drift_m": float(self.max_base_phase2_drift_m),
            "max_base_z_m": (float(self.max_base_z_m) if np.isfinite(self.max_base_z_m) else None),
            "max_right_pad_force_n": float(self.max_right_pad_force_n),
            "min_wrist_cam_clearance_m": (
                float(self.min_wrist_cam_clearance_m) if np.isfinite(self.min_wrist_cam_clearance_m) else None
            ),
            "camera_clearance_verified": bool(
                np.isfinite(self.min_wrist_cam_clearance_m)
                and self.min_wrist_cam_clearance_m >= self.spec.wrist_cam_clearance_m
            ),
            "max_tcp_tracking_mm": self.max_tcp_tracking_mm.tolist(),
            "collision_violations": int(self.collision_violations),
            "requested_target_xy_usd": (
                [float(self.requested_target_xy[0]), float(self.requested_target_xy[1])]
                if self.requested_target_xy is not None
                else None
            ),
            "measured_base_handoff": (
                self.measured_base_handoff.to_dict() if self.measured_base_handoff is not None else None
            ),
            "replan_boundary_tick": self.replan_boundary_tick,
            "replan_boundary_revalidated": bool(self.replan_boundary_frame_snapshot is not None),
            "phase2_replan": dict(self.phase2_replan_info) if self.phase2_replan_info is not None else None,
        }


# Re-export hard bimanual task evaluators after base helpers are defined (avoids circular imports).
from .evaluators_bimanual_cloth import (  # noqa: E402
    BimanualClothEvalSpec,
    BimanualClothFoldTaskEvaluator,
    DeformableClothFrame,
    evaluate_folded_cloth_geometry,
)
from .evaluators_cooperative_bimanual import (  # noqa: E402
    CooperativeBimanualStackEvalSpec,
    CooperativeBimanualStackTaskEvaluator,
)
from .evaluators_multicolor_sort import (  # noqa: E402
    MulticolorCubeSortEvalSpec,
    MulticolorCubeSortTaskEvaluator,
)

TASK_EVALUATOR_REGISTRY: dict[str, type[Any]] = {
    "cube_stack_v1": CubeStackTaskEvaluator,
    "bimanual_cube_sort_v1": BimanualCubeSortTaskEvaluator,
    "cooperative_stack_native_v0": CooperativeStackTaskEvaluator,
    "multicolor_cube_sort_v1": MulticolorCubeSortTaskEvaluator,
    "bimanual_cloth_fold_v1": BimanualClothFoldTaskEvaluator,
    "cooperative_stack_bimanual_v1": CooperativeBimanualStackTaskEvaluator,
    # supported-three is instantiated explicitly in native Stage1 dispatch (avoid import cycle).
}


def get_task_evaluator_class(task_id: str) -> type[Any]:
    """Return the 60 Hz evaluator class registered for ``task_id``."""
    if task_id not in TASK_EVALUATOR_REGISTRY:
        raise KeyError(
            f"No multi-object/deformable evaluator registered for task_id {task_id!r}; "
            f"expected one of {sorted(TASK_EVALUATOR_REGISTRY)}"
        )
    return TASK_EVALUATOR_REGISTRY[task_id]


__all__ = [
    "BimanualClothEvalSpec",
    "BimanualClothFoldTaskEvaluator",
    "BimanualCubeSortEvalSpec",
    "BimanualCubeSortTaskEvaluator",
    "CooperativeBimanualStackEvalSpec",
    "CooperativeBimanualStackTaskEvaluator",
    "CooperativeStackEvalSpec",
    "CooperativeStackTaskEvaluator",
    "CubeStackEvalSpec",
    "CubeStackTaskEvaluator",
    "DeformableClothFrame",
    "MultiObjectFrame",
    "MulticolorCubeSortEvalSpec",
    "MulticolorCubeSortTaskEvaluator",
    "TASK_EVALUATOR_REGISTRY",
    "compute_peg_in_fixture_metrics",
    "evaluate_folded_cloth_geometry",
    "get_task_evaluator_class",
    "make_multi_object_frame",
]
