"""Pure-CPU 60 Hz native evaluator for ``cooperative_stack_bimanual_v1``.

Evaluates the genuinely concurrent 3-cube bimanual cooperative stacking task
(``BlueBaseBlock`` -> ``RedCubeMid`` -> ``GreenCubeTop``) on ``MultiObjectFrame``:

- Rejects non-concurrent single-arm parked runs in Stage 1 and Stage 2.
- Enforces inter-arm clearance (>= 14.0 mm always, >= 25.0 mm during non-cograsp
  concurrent dual-arm motion), gripper-table >= 8.5 mm, measured wrist-camera
  clearance >= 15.0 mm, torque <= 3.35 Nm, speed <= 10.0 rad/s, joint limits,
  stage-aware forbidden contacts, and ``require_measured_kinematics=True``.
- Latches and revalidates BOTH fresh measured settle handoffs (Boundary 1: settled
  ``BlueBaseBlock``; Boundary 2: settled 2-cube ``BlueBaseBlock`` + ``RedCubeMid``
  tower) with strict stale-drift rejection (> 2.0 mm XY / > 1.0 mm Z / > 2.0 deg).
- Verifies 3-cube vertical stack alignment, upright tilt, real contact support
  forces (``BlueBaseBlock<->Table``, ``RedCubeMid<->BlueBaseBlock``,
  ``GreenCubeTop<->RedCubeMid``), settle dwell, and simultaneous folded-home retreat.

Zero Kit, Torch, CUDA, or simulator imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bimanual_so101.core.home_poses import home_pose_q_2x6, validate_home_pose_preset
from bimanual_so101.core.quaternions import wxyz_to_xyzw
from bimanual_so101.core.task_contract import (
    STRICT_EFFORT_LIMIT_NM,
    STRICT_HOME_TOL_DEG,
    STRICT_SPEED_LIMIT_RAD_S,
    STRICT_WRIST_CAM_CLEARANCE_M,
)
from bimanual_so101.factory.task_evaluators import (
    MultiObjectFrame,
    _normalize_limits_2x6x2,
    _pair_force,
    _quat_wxyz_err_deg,
    _quat_wxyz_tilt_deg,
)
from bimanual_so101.factory.tasks.cooperative_stack_bimanual import (
    COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M,
    COOP_BIMANUAL_INTER_ARM_MIN_M,
    COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG,
    MeasuredTowerSettleState,
    check_tower_settle_freshness,
)
from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256
from bimanual_so101.schedulegen.kinematics import (
    forward_kinematics,
    gripper_table_clearance,
    inter_arm_clearance,
    use_arm_layout,
)


@dataclass(frozen=True)
class CooperativeBimanualStackEvalSpec:
    physics_dt: float = 1.0 / 60.0
    contact_N: float = 0.05
    lift_hold_s: float = 0.5
    settle_hold_s: float = 0.5
    retreat_hold_s: float = 1.0
    min_concurrent_motion_s: float = 0.25
    concurrent_arm_active_deg: float = COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG
    lift_min_z_m: float = 0.060
    base_target_xy_tol_m: float = 0.025
    base_z_min_m: float = 0.017
    base_z_max_m: float = 0.023
    cube_max_tilt_deg: float = 15.0
    base_post_settle_max_xy_drift_m: float = 0.025
    mid_post_settle_max_xy_drift_m: float = 0.025
    stack_xy_tol_m: float = 0.018
    stack_dz_min_m: float = 0.036
    stack_dz_max_m: float = 0.045
    home_tol_deg: float = STRICT_HOME_TOL_DEG
    effort_limit_Nm: float = STRICT_EFFORT_LIMIT_NM
    speed_limit_rad_s: float = STRICT_SPEED_LIMIT_RAD_S
    wrist_cam_clearance_m: float = STRICT_WRIST_CAM_CLEARANCE_M
    gripper_table_clearance_m: float = 0.0085
    inter_arm_clearance_m: float = COOP_BIMANUAL_INTER_ARM_MIN_M
    concurrent_inter_arm_clearance_m: float = COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M
    timeout_s: float = 180.0


class CooperativeBimanualStackTaskEvaluator:
    """Strict 60 Hz 3-stage concurrent evaluator for ``cooperative_stack_bimanual_v1``."""

    REQUIRED_OBJECTS: tuple[str, ...] = ("BlueBaseBlock", "RedCubeMid", "GreenCubeTop")

    def __init__(
        self,
        limits: Sequence[Sequence[float]] | np.ndarray,
        adjacent: Any,
        *,
        spec: CooperativeBimanualStackEvalSpec = CooperativeBimanualStackEvalSpec(),
        home_pose_preset: str = "folded_home_v1",
        arm_layout_preset: str = "tabletop_parallel_v1",
    ) -> None:
        self.limits = _normalize_limits_2x6x2(limits)
        self.adjacent = set(adjacent)
        self.spec = spec
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        self.arm_layout_preset = str(arm_layout_preset)
        self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.reset_state()

    def reset_state(self) -> None:
        self.reset_verified = False
        self.flags: dict[str, bool] = {
            "stage1_right_base_lifted": False,
            "stage1_base_placed_settled": False,
            "stage1_left_mid_prestaged": False,
            "stage1_concurrent_motion": False,
            "boundary1_base_settled": False,
            "stage2_mid_stacked_settled": False,
            "stage2_right_top_prestaged": False,
            "stage2_concurrent_motion": False,
            "boundary2_mid_settled": False,
            "tower3_stacked_settled": False,
            "tower3_home_settled": False,
        }
        self.dwell: dict[str, float] = {
            "s1_base_lift": 0.0,
            "s1_base_settle": 0.0,
            "s1_mid_prestage": 0.0,
            "s1_right_home_no_left": 0.0,
            "s2_mid_settle": 0.0,
            "s2_top_prestage": 0.0,
            "s2_left_home_no_right": 0.0,
            "s3_tower_settle": 0.0,
            "s3_retreat_home": 0.0,
            "unsupported_mid": 0.0,
            "unsupported_top": 0.0,
        }
        self.max_dwell_s: dict[str, float] = dict(self.dwell)
        self.stage1_concurrent_overlap_s = 0.0
        self.stage2_concurrent_overlap_s = 0.0
        self.stage3_dual_retreat_overlap_s = 0.0
        self.cross_side_handover_detected = False
        self.failure: str | None = None
        self.start_t_s = 0.0
        self.last_t_s: float | None = None
        self.elapsed_s = 0.0
        self.max_speed = 0.0
        self.max_effort = 0.0
        self.min_wrist_cam_clearance_m = float("inf")
        self.min_gripper_table_clearance_m = float("inf")
        self.min_inter_arm_clearance_m = float("inf")
        self.min_concurrent_inter_arm_clearance_m = float("inf")
        self.stage1_min_concurrent_ia_m = float("inf")
        self.stage2_min_concurrent_ia_m = float("inf")
        self.max_tcp_tracking_mm = np.zeros(2, dtype=np.float64)
        self.collision_violations = 0
        self.requested_target_xy: np.ndarray | None = None
        self.green_spawn_side: str = "right"
        self.initial_green_xy: np.ndarray | None = None

        self.latched_boundary1_state: MeasuredTowerSettleState | None = None
        self.measured_boundary1_state: MeasuredTowerSettleState | None = None
        self.replan1_boundary_tick: int | None = None
        self.replan1_boundary_snapshot: dict[str, Any] | None = None
        self.boundary1_latch_to_replan_drift: dict[str, float] | None = None
        self.phase2_tape_12d_f64: np.ndarray | None = None
        self.phase2_replan_info: dict[str, Any] | None = None

        self.latched_boundary2_state: MeasuredTowerSettleState | None = None
        self.measured_boundary2_state: MeasuredTowerSettleState | None = None
        self.replan2_boundary_tick: int | None = None
        self.replan2_boundary_snapshot: dict[str, Any] | None = None
        self.boundary2_latch_to_replan_drift: dict[str, float] | None = None
        self.phase3_tape_12d_f64: np.ndarray | None = None
        self.phase3_replan_info: dict[str, Any] | None = None
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    @property
    def phase(self) -> str:
        if self.flags["tower3_home_settled"]:
            return "tower3_home_settled"
        if self.flags["tower3_stacked_settled"]:
            return "tower3_stacked_settled"
        if self.flags["boundary2_mid_settled"]:
            return "boundary2_mid_settled"
        if self.flags["stage2_mid_stacked_settled"]:
            return "stage2_mid_stacked_settled"
        if self.flags["boundary1_base_settled"]:
            return "boundary1_base_settled"
        if self.flags["stage1_base_placed_settled"]:
            return "stage1_base_placed_settled"
        if self.flags["stage1_right_base_lifted"]:
            return "stage1_concurrent_active"
        return "approach_stage1"

    @property
    def success(self) -> bool:
        return bool(
            self.reset_verified
            and self.failure is None
            and self.measured_boundary1_state is not None
            and self.measured_boundary2_state is not None
            and all(self.flags.values())
        )

    def _kinematic_clearances(
        self,
        frame: MultiObjectFrame,
        *,
        left_carrying: bool,
        right_carrying: bool,
        cograsp_mode: bool,
    ) -> tuple[float, float]:
        with use_arm_layout(self.arm_layout_preset):
            fk_l = forward_kinematics(frame.q[0, :5], "left")
            fk_r = forward_kinematics(frame.q[1, :5], "right")
            g_l = float(frame.q[0, 5])
            g_r = float(frame.q[1, 5])
            grip_clr = min(gripper_table_clearance(fk_l, g_l), gripper_table_clearance(fk_r, g_r))
            ia_clr = inter_arm_clearance(
                fk_l,
                fk_r,
                left_carrying=left_carrying,
                right_carrying=right_carrying,
                cograsp_mode=cograsp_mode,
                left_gripper_q=g_l,
                right_gripper_q=g_r,
            )
        return float(grip_clr), float(ia_clr)

    def _check_common_guards(
        self,
        frame: MultiObjectFrame,
        *,
        stage: int,
        left_carrying: bool,
        right_carrying: bool,
        cograsp_mode: bool,
        left_home_err_deg: float,
        right_home_err_deg: float,
    ) -> tuple[float, float, float] | None:
        cam_clr_min = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        if cam_clr_min < self.spec.wrist_cam_clearance_m:
            self._fail("wrist_camera_clearance_clip")
            return None
        if (
            float(np.abs(frame.qd).max()) > self.spec.speed_limit_rad_s + 0.05
            or float(np.abs(frame.effort).max()) > self.spec.effort_limit_Nm + 0.05
        ):
            self._fail("actuator_limit")
            return None
        if np.any(frame.q < self.limits[:, :, 0] - 0.001) or np.any(frame.q > self.limits[:, :, 1] + 0.001):
            self._fail("joint_position_limit")
            return None

        grip_clr, ia_clr = self._kinematic_clearances(
            frame, left_carrying=left_carrying, right_carrying=right_carrying, cograsp_mode=cograsp_mode
        )
        if grip_clr < self.spec.gripper_table_clearance_m:
            self._fail("gripper_table_clearance_clip")
            return None
        if ia_clr < self.spec.inter_arm_clearance_m:
            self._fail("inter_arm_collision")
            return None
        both_active = (
            left_home_err_deg >= self.spec.concurrent_arm_active_deg
            and right_home_err_deg >= self.spec.concurrent_arm_active_deg
        )
        if both_active and not cograsp_mode and ia_clr < self.spec.concurrent_inter_arm_clearance_m:
            self._fail("concurrent_inter_arm_clearance_violation")
            return None

        # Stage-aware forbidden contact audit.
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
            if body in ("gripper", "jaw"):
                if stage == 1:
                    if (side == "right" and dst == "BlueBaseBlock") or (side == "left" and dst == "RedCubeMid"):
                        allowed = True
                elif stage == 2:
                    if (side == "left" and dst == "RedCubeMid") or (side == "right" and dst == "GreenCubeTop"):
                        allowed = True
                    if self.green_spawn_side == "left" and side == "left" and dst == "GreenCubeTop":
                        allowed = True
                else:
                    if side == "right" and dst == "GreenCubeTop":
                        allowed = True
            if not allowed:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{src}:{dst}")
                return None

        return cam_clr_min, grip_clr, ia_clr

    def reset(
        self,
        frame: MultiObjectFrame,
        expected_blue_xy: Sequence[float],
        expected_red_xy: Sequence[float],
        expected_green_xy: Sequence[float],
        requested_target_xy: Sequence[float],
        *,
        green_spawn_side: str = "right",
        expected_blue_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        expected_red_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        expected_green_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        if green_spawn_side not in ("right", "left"):
            raise ValueError(f"green_spawn_side must be 'right' or 'left', got {green_spawn_side!r}")
        try:
            frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
            blue = np.asarray(frame.objects["BlueBaseBlock"], dtype=np.float64)
            red = np.asarray(frame.objects["RedCubeMid"], dtype=np.float64)
            green = np.asarray(frame.objects["GreenCubeTop"], dtype=np.float64)
            b_exp = np.asarray(expected_blue_xy, dtype=np.float64)
            r_exp = np.asarray(expected_red_xy, dtype=np.float64)
            g_exp = np.asarray(expected_green_xy, dtype=np.float64)
            tgt_xy = np.asarray(requested_target_xy, dtype=np.float64)
            if any(v.shape != (2,) or not np.isfinite(v).all() for v in (b_exp, r_exp, g_exp, tgt_xy)):
                raise ValueError("Expected finite (2,) coordinates for cubes and target")
            if float(frame.t_s) < 0.0:
                raise ValueError("negative_frame_timestamp")
        except ValueError as exc:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"CooperativeBimanualStack reset prerequisite failed: {exc}") from exc

        b_err = float(np.linalg.norm(blue[:3] - np.r_[b_exp, 0.020]))
        r_err = float(np.linalg.norm(red[:3] - np.r_[r_exp, 0.020]))
        g_err = float(np.linalg.norm(green[:3] - np.r_[g_exp, 0.020]))
        b_ang = _quat_wxyz_err_deg(blue[3:7], np.asarray(expected_blue_quat_wxyz, dtype=np.float64))
        r_ang = _quat_wxyz_err_deg(red[3:7], np.asarray(expected_red_quat_wxyz, dtype=np.float64))
        g_ang = _quat_wxyz_err_deg(green[3:7], np.asarray(expected_green_quat_wxyz, dtype=np.float64))
        home_err_rad = float(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))
        b_tbl = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        r_tbl = _pair_force(frame.pair_forces, "RedCubeMid", "Table")
        g_tbl = _pair_force(frame.pair_forces, "GreenCubeTop", "Table")
        max_cc = max(
            _pair_force(frame.pair_forces, "BlueBaseBlock", "RedCubeMid"),
            _pair_force(frame.pair_forces, "BlueBaseBlock", "GreenCubeTop"),
            _pair_force(frame.pair_forces, "RedCubeMid", "GreenCubeTop"),
        )
        max_pad = max(float(np.max(frame.object_pad_forces[k])) for k in self.REQUIRED_OBJECTS)
        min_cam_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        grip_clr, ia_clr = self._kinematic_clearances(frame, left_carrying=False, right_carrying=False, cograsp_mode=False)

        metrics = {
            "blue_pos_err_mm": b_err * 1000.0,
            "red_pos_err_mm": r_err * 1000.0,
            "green_pos_err_mm": g_err * 1000.0,
            "blue_ang_err_deg": b_ang,
            "red_ang_err_deg": r_ang,
            "green_ang_err_deg": g_ang,
            "home_err_deg": float(np.degrees(home_err_rad)),
            "blue_table_n": b_tbl,
            "red_table_n": r_tbl,
            "green_table_n": g_tbl,
            "max_cube_cube_n": max_cc,
            "max_pad_n": max_pad,
            "min_wrist_cam_clearance_m": min_cam_m,
            "min_gripper_table_clearance_m": grip_clr,
            "min_inter_arm_clearance_m": ia_clr,
        }
        if (
            b_err > 0.002
            or r_err > 0.002
            or g_err > 0.002
            or b_ang > 1.0
            or r_ang > 1.0
            or g_ang > 1.0
            or home_err_rad > np.deg2rad(1.0)
            or float(np.max(np.abs(frame.qd))) > 0.025
            or any(float(np.linalg.norm(obj[7:10])) > 0.025 for obj in (blue, red, green))
            or any(float(np.linalg.norm(obj[10:13])) > 0.10 for obj in (blue, red, green))
            or max_pad >= self.spec.contact_N
            or max_cc >= self.spec.contact_N
            or min_cam_m < self.spec.wrist_cam_clearance_m
            or grip_clr < self.spec.gripper_table_clearance_m
            or ia_clr < self.spec.inter_arm_clearance_m
            or not (0.45 < b_tbl < 0.95)
            or not (0.30 < r_tbl < 0.70)
            or not (0.30 < g_tbl < 0.70)
        ):
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"CooperativeBimanualStack reset check failed: {metrics}")

        self.reset_state()
        self.reset_metrics = metrics
        self.requested_target_xy = tgt_xy.copy()
        self.green_spawn_side = str(green_spawn_side)
        self.initial_green_xy = green[:2].copy()
        self.start_t_s = float(frame.t_s)
        self.last_t_s = float(frame.t_s)
        self.min_wrist_cam_clearance_m = min_cam_m
        self.min_gripper_table_clearance_m = grip_clr
        self.min_inter_arm_clearance_m = ia_clr
        self.reset_verified = True

    def update(self, frame: MultiObjectFrame) -> None:
        if self.failure is not None:
            return
        if not self.reset_verified or self.requested_target_xy is None or self.last_t_s is None:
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

        blue = frame.objects["BlueBaseBlock"]
        red = frame.objects["RedCubeMid"]
        green = frame.objects["GreenCubeTop"]
        if float(blue[2]) < -0.02 or float(red[2]) < -0.02 or float(green[2]) < -0.02:
            self._fail("object_fell_off_table")
            return

        blue_pads = frame.object_pad_forces["BlueBaseBlock"]
        red_pads = frame.object_pad_forces["RedCubeMid"]
        green_pads = frame.object_pad_forces["GreenCubeTop"]

        left_err_deg = float(np.degrees(np.max(np.abs(frame.q[0, :5] - self.home_q_2x5[0]))))
        right_err_deg = float(np.degrees(np.max(np.abs(frame.q[1, :5] - self.home_q_2x5[1]))))
        both_active = (
            left_err_deg >= self.spec.concurrent_arm_active_deg
            and right_err_deg >= self.spec.concurrent_arm_active_deg
        )

        left_carry = (
            float(np.min(red_pads[0])) >= self.spec.contact_N
            or (self.green_spawn_side == "left" and float(np.min(green_pads[0])) >= self.spec.contact_N)
        )
        right_carry = (
            float(np.min(blue_pads[1])) >= self.spec.contact_N
            or float(np.min(green_pads[1])) >= self.spec.contact_N
        )
        in_cograsp = (
            self.green_spawn_side == "left"
            and bool(self.flags["boundary1_base_settled"])
            and not bool(self.flags["boundary2_mid_settled"])
            and float(np.min(green_pads[0])) >= self.spec.contact_N
            and float(np.min(green_pads[1])) >= self.spec.contact_N
        )
        if in_cograsp:
            self.cross_side_handover_detected = True

        stage = 1 if not self.flags["boundary1_base_settled"] else (2 if not self.flags["boundary2_mid_settled"] else 3)
        guard_res = self._check_common_guards(
            frame,
            stage=stage,
            left_carrying=left_carry,
            right_carrying=right_carry,
            cograsp_mode=in_cograsp,
            left_home_err_deg=left_err_deg,
            right_home_err_deg=right_err_deg,
        )
        if guard_res is None:
            return
        cam_clr_min, grip_clr, ia_clr = guard_res
        self.min_wrist_cam_clearance_m = min(self.min_wrist_cam_clearance_m, cam_clr_min)
        self.min_gripper_table_clearance_m = min(self.min_gripper_table_clearance_m, grip_clr)
        self.min_inter_arm_clearance_m = min(self.min_inter_arm_clearance_m, ia_clr)
        if both_active and not in_cograsp:
            self.min_concurrent_inter_arm_clearance_m = min(self.min_concurrent_inter_arm_clearance_m, ia_clr)
        self.max_speed = max(self.max_speed, float(np.abs(frame.qd).max()))
        self.max_effort = max(self.max_effort, float(np.abs(frame.effort).max()))
        self.max_tcp_tracking_mm = np.maximum(
            self.max_tcp_tracking_mm,
            np.linalg.norm(frame.tcp[:, :3, 3] - frame.desired_tcp[:, :3, 3], axis=1) * 1000.0,
        )

        blue_tbl_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        red_tbl_n = _pair_force(frame.pair_forces, "RedCubeMid", "Table")
        green_tbl_n = _pair_force(frame.pair_forces, "GreenCubeTop", "Table")
        red_blue_n = _pair_force(frame.pair_forces, "RedCubeMid", "BlueBaseBlock")
        green_red_n = _pair_force(frame.pair_forces, "GreenCubeTop", "RedCubeMid")
        green_blue_n = _pair_force(frame.pair_forces, "GreenCubeTop", "BlueBaseBlock")
        arms_home = left_err_deg < self.spec.home_tol_deg and right_err_deg < self.spec.home_tol_deg

        if stage == 1:
            if both_active:
                self.stage1_concurrent_overlap_s += dt
                self.stage1_min_concurrent_ia_m = min(self.stage1_min_concurrent_ia_m, ia_clr)
                if self.stage1_concurrent_overlap_s + 1e-9 >= self.spec.min_concurrent_motion_s:
                    self.flags["stage1_concurrent_motion"] = True

            # Right lifts BlueBaseBlock
            right_supp_blue = float(np.min(blue_pads[1])) >= self.spec.contact_N
            lifted_b = float(blue[2]) >= self.spec.lift_min_z_m and right_supp_blue
            self.dwell["s1_base_lift"] = self.dwell["s1_base_lift"] + dt if lifted_b else 0.0
            self.max_dwell_s["s1_base_lift"] = max(self.max_dwell_s["s1_base_lift"], self.dwell["s1_base_lift"])
            if self.dwell["s1_base_lift"] + 1e-9 >= self.spec.lift_hold_s:
                self.flags["stage1_right_base_lifted"] = True

            # Left concurrently lifts & pre-stages RedCubeMid
            left_supp_red = float(np.min(red_pads[0])) >= self.spec.contact_N
            mid_pre_now = (
                float(red[2]) >= self.spec.lift_min_z_m
                and left_supp_red
                and left_err_deg >= self.spec.concurrent_arm_active_deg
            )
            self.dwell["s1_mid_prestage"] = self.dwell["s1_mid_prestage"] + dt if mid_pre_now else 0.0
            self.max_dwell_s["s1_mid_prestage"] = max(self.max_dwell_s["s1_mid_prestage"], self.dwell["s1_mid_prestage"])
            if self.dwell["s1_mid_prestage"] + 1e-9 >= self.spec.lift_hold_s:
                self.flags["stage1_left_mid_prestaged"] = True

            # BlueBaseBlock placed & settled on Table
            no_pads_blue = float(np.max(blue_pads)) < self.spec.contact_N
            blue_rest = (
                float(np.linalg.norm(blue[7:10])) < 0.015
                and float(np.linalg.norm(blue[10:13])) < 0.15
            )
            blue_placed_now = (
                self.flags["stage1_right_base_lifted"]
                and no_pads_blue
                and float(np.linalg.norm(blue[:2] - self.requested_target_xy)) <= self.spec.base_target_xy_tol_m
                and self.spec.base_z_min_m <= float(blue[2]) <= self.spec.base_z_max_m
                and _quat_wxyz_tilt_deg(blue[3:7]) <= self.spec.cube_max_tilt_deg
                and 0.45 <= blue_tbl_n <= 0.95
                and red_blue_n < self.spec.contact_N
                and green_blue_n < self.spec.contact_N
                and blue_rest
            )
            self.dwell["s1_base_settle"] = self.dwell["s1_base_settle"] + dt if blue_placed_now else 0.0
            self.max_dwell_s["s1_base_settle"] = max(self.max_dwell_s["s1_base_settle"], self.dwell["s1_base_settle"])
            if self.dwell["s1_base_settle"] + 1e-9 >= self.spec.settle_hold_s:
                self.flags["stage1_base_placed_settled"] = True

            # Detect non-concurrent Stage 1 (Right finished & returned home while Left stayed parked!).
            right_home_left_parked = (
                self.flags["stage1_base_placed_settled"]
                and right_err_deg < self.spec.home_tol_deg
                and (not self.flags["stage1_concurrent_motion"] or not self.flags["stage1_left_mid_prestaged"])
            )
            self.dwell["s1_right_home_no_left"] = self.dwell["s1_right_home_no_left"] + dt if right_home_left_parked else 0.0
            if self.dwell["s1_right_home_no_left"] + 1e-9 >= 0.5:
                self._fail("non_concurrent_stage1_left_parked")
                return

            # Latch Boundary 1 when BlueBaseBlock settled, Right clear at home, and Left actively holds lifted RedCubeMid.
            if (
                self.flags["stage1_base_placed_settled"]
                and blue_placed_now
                and self.flags["stage1_left_mid_prestaged"]
                and self.flags["stage1_concurrent_motion"]
                and mid_pre_now
                and right_err_deg < self.spec.home_tol_deg
            ):
                q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in blue[3:7]))
                st1 = MeasuredTowerSettleState(
                    source="measured_physics_state",
                    replan_stage=1,
                    t_s=float(frame.t_s),
                    base_pose_xyzw=(float(blue[0]), float(blue[1]), float(blue[2]), *q_xyzw),
                    base_lin_vel_mps=(float(blue[7]), float(blue[8]), float(blue[9])),
                    base_ang_vel_rad_s=(float(blue[10]), float(blue[11]), float(blue[12])),
                    base_table_force_n=float(blue_tbl_n),
                    max_settled_pad_force_n=float(np.max(blue_pads)),
                    settle_dwell_s=float(self.max_dwell_s["s1_base_settle"]),
                    min_concurrent_inter_arm_clearance_m=float(
                        min(self.stage1_min_concurrent_ia_m, ia_clr)
                    ),
                    staging_arm="left",
                    staging_arm_q_6d=tuple(float(v) for v in frame.q[0]),
                    staging_arm_hold_force_n=float(np.min(red_pads[0])),
                    staging_cube_z_m=float(red[2]),
                    retreating_arm_q_6d=tuple(float(v) for v in frame.q[1]),
                    requested_target_xy_usd=(float(self.requested_target_xy[0]), float(self.requested_target_xy[1])),
                    green_spawn_side=self.green_spawn_side,
                )
                try:
                    st1.validate()
                except ValueError as exc:
                    self._fail(f"invalid_boundary1_measured_state:{exc}")
                    return
                self.latched_boundary1_state = st1
                self.measured_boundary1_state = st1
                self.flags["boundary1_base_settled"] = True

        elif stage == 2:
            assert self.measured_boundary1_state is not None
            b1_xy = np.asarray(self.measured_boundary1_state.base_pose_xyzw[:2], dtype=np.float64)
            if (
                float(np.linalg.norm(blue[:2] - b1_xy)) > self.spec.base_post_settle_max_xy_drift_m
                or _quat_wxyz_tilt_deg(blue[3:7]) > self.spec.cube_max_tilt_deg
            ):
                self._fail("base_block_displaced_stage2")
                return

            if both_active:
                self.stage2_concurrent_overlap_s += dt
                if not in_cograsp:
                    self.stage2_min_concurrent_ia_m = min(self.stage2_min_concurrent_ia_m, ia_clr)
                if self.stage2_concurrent_overlap_s + 1e-9 >= self.spec.min_concurrent_motion_s:
                    self.flags["stage2_concurrent_motion"] = True

            # Right concurrently grasps & lifts GreenCubeTop
            right_supp_green = float(np.min(green_pads[1])) >= self.spec.contact_N
            left_clear_green = float(np.max(green_pads[0])) < self.spec.contact_N
            top_pre_now = (
                float(green[2]) >= self.spec.lift_min_z_m
                and right_supp_green
                and left_clear_green
                and right_err_deg >= self.spec.concurrent_arm_active_deg
            )
            self.dwell["s2_top_prestage"] = self.dwell["s2_top_prestage"] + dt if top_pre_now else 0.0
            self.max_dwell_s["s2_top_prestage"] = max(self.max_dwell_s["s2_top_prestage"], self.dwell["s2_top_prestage"])
            if self.dwell["s2_top_prestage"] + 1e-9 >= self.spec.lift_hold_s:
                self.flags["stage2_right_top_prestaged"] = True

            # RedCubeMid stacked & settled on BlueBaseBlock
            no_pads_tower2 = float(np.max(blue_pads)) < self.spec.contact_N and float(np.max(red_pads)) < self.spec.contact_N
            xy_mid = float(np.linalg.norm(red[:2] - blue[:2]))
            dz_mid = float(red[2] - blue[2])
            rest2 = (
                float(np.linalg.norm(blue[7:10])) < 0.015
                and float(np.linalg.norm(blue[10:13])) < 0.15
                and float(np.linalg.norm(red[7:10])) < 0.015
                and float(np.linalg.norm(red[10:13])) < 0.15
            )
            # Detect floating unsupported RedCubeMid (no pads, resting at stacked height, zero support force!)
            floating_mid = (
                no_pads_tower2
                and rest2
                and float(red[2]) >= 0.045
                and red_blue_n < self.spec.contact_N
                and red_tbl_n < self.spec.contact_N
            )
            self.dwell["unsupported_mid"] = self.dwell["unsupported_mid"] + dt if floating_mid else 0.0
            if self.dwell["unsupported_mid"] + 1e-9 >= 0.15:
                self._fail("missing_support_force:RedCubeMid:BlueBaseBlock")
                return

            mid_stacked_now = (
                no_pads_tower2
                and xy_mid <= self.spec.stack_xy_tol_m
                and self.spec.stack_dz_min_m <= dz_mid <= self.spec.stack_dz_max_m
                and _quat_wxyz_tilt_deg(red[3:7]) <= self.spec.cube_max_tilt_deg
                and 0.30 <= red_blue_n <= 0.75
                and red_tbl_n < self.spec.contact_N
                and 0.80 <= blue_tbl_n <= 1.60
                and green_red_n < self.spec.contact_N
                and green_blue_n < self.spec.contact_N
                and rest2
            )
            self.dwell["s2_mid_settle"] = self.dwell["s2_mid_settle"] + dt if mid_stacked_now else 0.0
            self.max_dwell_s["s2_mid_settle"] = max(self.max_dwell_s["s2_mid_settle"], self.dwell["s2_mid_settle"])
            if self.dwell["s2_mid_settle"] + 1e-9 >= self.spec.settle_hold_s:
                self.flags["stage2_mid_stacked_settled"] = True

            # Detect non-concurrent Stage 2 (Left stacked & returned home while Right stayed parked!).
            left_home_right_parked = (
                self.flags["stage2_mid_stacked_settled"]
                and left_err_deg < self.spec.home_tol_deg
                and (not self.flags["stage2_concurrent_motion"] or not self.flags["stage2_right_top_prestaged"])
            )
            self.dwell["s2_left_home_no_right"] = self.dwell["s2_left_home_no_right"] + dt if left_home_right_parked else 0.0
            if self.dwell["s2_left_home_no_right"] + 1e-9 >= 0.5:
                self._fail("non_concurrent_stage2_right_parked")
                return

            # Latch Boundary 2 when 2-cube tower settled, Left clear of all cubes, and Right actively holds GreenCubeTop.
            if (
                self.flags["stage2_mid_stacked_settled"]
                and mid_stacked_now
                and self.flags["stage2_right_top_prestaged"]
                and self.flags["stage2_concurrent_motion"]
                and top_pre_now
                and not in_cograsp
            ):
                b_q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in blue[3:7]))
                m_q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in red[3:7]))
                eff_ia = min(self.stage2_min_concurrent_ia_m, ia_clr)
                st2 = MeasuredTowerSettleState(
                    source="measured_physics_state",
                    replan_stage=2,
                    t_s=float(frame.t_s),
                    base_pose_xyzw=(float(blue[0]), float(blue[1]), float(blue[2]), *b_q_xyzw),
                    base_lin_vel_mps=(float(blue[7]), float(blue[8]), float(blue[9])),
                    base_ang_vel_rad_s=(float(blue[10]), float(blue[11]), float(blue[12])),
                    base_table_force_n=float(blue_tbl_n),
                    mid_pose_xyzw=(float(red[0]), float(red[1]), float(red[2]), *m_q_xyzw),
                    mid_lin_vel_mps=(float(red[7]), float(red[8]), float(red[9])),
                    mid_ang_vel_rad_s=(float(red[10]), float(red[11]), float(red[12])),
                    mid_base_force_n=float(red_blue_n),
                    mid_table_force_n=float(red_tbl_n),
                    max_settled_pad_force_n=float(max(np.max(blue_pads), np.max(red_pads))),
                    settle_dwell_s=float(self.max_dwell_s["s2_mid_settle"]),
                    min_concurrent_inter_arm_clearance_m=float(eff_ia),
                    staging_arm="right",
                    staging_arm_q_6d=tuple(float(v) for v in frame.q[1]),
                    staging_arm_hold_force_n=float(np.min(green_pads[1])),
                    staging_cube_z_m=float(green[2]),
                    retreating_arm_q_6d=tuple(float(v) for v in frame.q[0]),
                    requested_target_xy_usd=(float(self.requested_target_xy[0]), float(self.requested_target_xy[1])),
                    green_spawn_side=self.green_spawn_side,
                )
                try:
                    st2.validate()
                except ValueError as exc:
                    self._fail(f"invalid_boundary2_measured_state:{exc}")
                    return
                self.latched_boundary2_state = st2
                self.measured_boundary2_state = st2
                self.flags["boundary2_mid_settled"] = True

        else:
            assert self.measured_boundary2_state is not None
            assert self.measured_boundary2_state.mid_pose_xyzw is not None
            b2_xy = np.asarray(self.measured_boundary2_state.base_pose_xyzw[:2], dtype=np.float64)
            m2_xy = np.asarray(self.measured_boundary2_state.mid_pose_xyzw[:2], dtype=np.float64)
            if (
                float(np.linalg.norm(blue[:2] - b2_xy)) > self.spec.base_post_settle_max_xy_drift_m
                or _quat_wxyz_tilt_deg(blue[3:7]) > self.spec.cube_max_tilt_deg
            ):
                self._fail("tower_base_displaced_stage3")
                return
            if (
                float(np.linalg.norm(red[:2] - m2_xy)) > self.spec.mid_post_settle_max_xy_drift_m
                or _quat_wxyz_tilt_deg(red[3:7]) > self.spec.cube_max_tilt_deg
                or float(red[2]) < 0.045
            ):
                self._fail("tower_mid_collapsed_stage3")
                return

            if both_active:
                self.stage3_dual_retreat_overlap_s += dt

            no_pads_all = (
                float(np.max(blue_pads)) < self.spec.contact_N
                and float(np.max(red_pads)) < self.spec.contact_N
                and float(np.max(green_pads)) < self.spec.contact_N
            )
            rest3 = all(
                float(np.linalg.norm(obj[7:10])) < 0.015 and float(np.linalg.norm(obj[10:13])) < 0.15
                for obj in (blue, red, green)
            )
            # Detect missing support force on GreenCubeTop / RedCubeMid / BlueBaseBlock when released & resting!
            if no_pads_all and rest3 and float(green[2]) >= 0.080:
                if green_red_n < self.spec.contact_N or red_blue_n < self.spec.contact_N or blue_tbl_n < self.spec.contact_N:
                    self.dwell["unsupported_top"] += dt
                    if self.dwell["unsupported_top"] + 1e-9 >= 0.15:
                        self._fail("missing_support_force:tower3")
                        return
                else:
                    self.dwell["unsupported_top"] = 0.0
            else:
                self.dwell["unsupported_top"] = 0.0

            xy_mid = float(np.linalg.norm(red[:2] - blue[:2]))
            dz_mid = float(red[2] - blue[2])
            xy_top = float(np.linalg.norm(green[:2] - red[:2]))
            dz_top = float(green[2] - red[2])

            tower3_now = (
                no_pads_all
                and rest3
                and self.spec.base_z_min_m <= float(blue[2]) <= self.spec.base_z_max_m
                and xy_mid <= self.spec.stack_xy_tol_m
                and self.spec.stack_dz_min_m <= dz_mid <= self.spec.stack_dz_max_m
                and xy_top <= self.spec.stack_xy_tol_m
                and self.spec.stack_dz_min_m <= dz_top <= self.spec.stack_dz_max_m
                and _quat_wxyz_tilt_deg(blue[3:7]) <= self.spec.cube_max_tilt_deg
                and _quat_wxyz_tilt_deg(red[3:7]) <= self.spec.cube_max_tilt_deg
                and _quat_wxyz_tilt_deg(green[3:7]) <= self.spec.cube_max_tilt_deg
                and 1.15 <= blue_tbl_n <= 2.25
                and 0.65 <= red_blue_n <= 1.35
                and 0.30 <= green_red_n <= 0.75
                and red_tbl_n < self.spec.contact_N
                and green_tbl_n < self.spec.contact_N
                and green_blue_n < self.spec.contact_N
            )
            self.dwell["s3_tower_settle"] = self.dwell["s3_tower_settle"] + dt if tower3_now else 0.0
            self.max_dwell_s["s3_tower_settle"] = max(self.max_dwell_s["s3_tower_settle"], self.dwell["s3_tower_settle"])
            if self.dwell["s3_tower_settle"] + 1e-9 >= self.spec.settle_hold_s:
                self.flags["tower3_stacked_settled"] = True

            retreat_now = self.flags["tower3_stacked_settled"] and tower3_now and arms_home
            self.dwell["s3_retreat_home"] = self.dwell["s3_retreat_home"] + dt if retreat_now else 0.0
            self.max_dwell_s["s3_retreat_home"] = max(self.max_dwell_s["s3_retreat_home"], self.dwell["s3_retreat_home"])
            if self.dwell["s3_retreat_home"] + 1e-9 >= self.spec.retreat_hold_s:
                self.flags["tower3_home_settled"] = True

        if self.elapsed_s >= self.spec.timeout_s and not self.success:
            self._fail("timeout")

    def revalidate_boundary1_at_replan(self, frame: MultiObjectFrame, *, boundary_tick: int) -> MeasuredTowerSettleState:
        """Revalidate live settled BlueBaseBlock + concurrent Left pre-stage at exact Replan Boundary 1."""
        if not self.reset_verified or self.failure is not None:
            raise ValueError(f"Cannot revalidate Boundary 1 (reset={self.reset_verified}, failure={self.failure!r})")
        if (
            self.flags.get("boundary1_base_settled") is not True
            or self.latched_boundary1_state is None
            or self.requested_target_xy is None
            or self.last_t_s is None
        ):
            raise ValueError("Cannot revalidate Boundary 1 before boundary1_base_settled is latched")
        if type(boundary_tick) is not int or boundary_tick <= 0:
            raise ValueError(f"boundary_tick must be strict positive int, got {boundary_tick!r}")

        frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
        t_now = float(frame.t_s)
        if t_now < float(self.latched_boundary1_state.t_s) - 1e-6:
            raise ValueError("replan1_boundary_stale_timestamp")
        if t_now < float(self.last_t_s) - 1e-4 or (t_now - float(self.last_t_s)) > self.spec.physics_dt + 1e-4:
            raise ValueError("replan1_boundary_timestamp_gap")

        blue = np.asarray(frame.objects["BlueBaseBlock"], dtype=np.float64)
        red = np.asarray(frame.objects["RedCubeMid"], dtype=np.float64)
        blue_pads = np.asarray(frame.object_pad_forces["BlueBaseBlock"], dtype=np.float64)
        red_pads = np.asarray(frame.object_pad_forces["RedCubeMid"], dtype=np.float64)
        blue_tbl_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        red_blue_n = _pair_force(frame.pair_forces, "RedCubeMid", "BlueBaseBlock")
        if red_blue_n >= self.spec.contact_N:
            raise ValueError(f"replan1_boundary_red_base_contact: {red_blue_n:.4f} N")

        min_cam_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        if min_cam_m < self.spec.wrist_cam_clearance_m:
            raise ValueError(f"replan1_boundary_camera_clip: {min_cam_m:.5f} m")
        grip_clr, ia_clr = self._kinematic_clearances(frame, left_carrying=True, right_carrying=False, cograsp_mode=False)
        if grip_clr < self.spec.gripper_table_clearance_m or ia_clr < self.spec.concurrent_inter_arm_clearance_m:
            raise ValueError(f"replan1_boundary_clearance_violation: grip={grip_clr:.4f}, ia={ia_clr:.4f}")

        q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in blue[3:7]))
        fresh = MeasuredTowerSettleState(
            source="measured_physics_state",
            replan_stage=1,
            t_s=t_now,
            base_pose_xyzw=(float(blue[0]), float(blue[1]), float(blue[2]), *q_xyzw),
            base_lin_vel_mps=(float(blue[7]), float(blue[8]), float(blue[9])),
            base_ang_vel_rad_s=(float(blue[10]), float(blue[11]), float(blue[12])),
            base_table_force_n=float(blue_tbl_n),
            max_settled_pad_force_n=float(np.max(blue_pads)),
            settle_dwell_s=float(self.max_dwell_s["s1_base_settle"]),
            min_concurrent_inter_arm_clearance_m=float(min(self.stage1_min_concurrent_ia_m, ia_clr)),
            staging_arm="left",
            staging_arm_q_6d=tuple(float(v) for v in frame.q[0]),
            staging_arm_hold_force_n=float(np.min(red_pads[0])),
            staging_cube_z_m=float(red[2]),
            retreating_arm_q_6d=tuple(float(v) for v in frame.q[1]),
            requested_target_xy_usd=(float(self.requested_target_xy[0]), float(self.requested_target_xy[1])),
            green_spawn_side=self.green_spawn_side,
        )
        drift = check_tower_settle_freshness(self.latched_boundary1_state, fresh)
        self.measured_boundary1_state = fresh
        self.replan1_boundary_tick = int(boundary_tick)
        self.boundary1_latch_to_replan_drift = drift
        self.replan1_boundary_snapshot = {
            "t_s": t_now,
            "base_state_xyzw": np.array(
                [*fresh.base_pose_xyzw, *fresh.base_lin_vel_mps, *fresh.base_ang_vel_rad_s], dtype=np.float64
            ),
            "q_12": np.asarray(frame.q, dtype=np.float64).reshape(12).copy(),
            "forces": np.array([float(blue_tbl_n), float(np.max(blue_pads)), float(np.min(red_pads[0])), float(min_cam_m)], dtype=np.float64),
        }
        return fresh

    def record_mid_replan(self, replan_result: Any, *, boundary_tick: int | None = None) -> None:
        """Attach validated Stage-2 online replan provenance and exact float64 tape digest."""
        if getattr(replan_result, "replan_stage", None) != 1:
            raise ValueError("record_mid_replan requires replan_stage == 1")
        if getattr(replan_result, "used_measured_pose", None) is not True:
            raise ValueError("record_mid_replan requires used_measured_pose=True")
        if getattr(replan_result, "replan_from_measured_tower", None) is not True:
            raise ValueError("record_mid_replan requires replan_from_measured_tower=True")
        tape_f64 = np.ascontiguousarray(getattr(replan_result, "phase_tape_12d"), dtype=np.float64)
        actual_sha = compute_phase2_tape_sha256(tape_f64)
        claimed_sha = str(getattr(replan_result, "phase_motion_sha256", ""))
        if claimed_sha != actual_sha:
            raise ValueError(f"record_mid_replan phase_motion_sha256 mismatch: {claimed_sha!r} != {actual_sha!r}")
        bt = self.replan1_boundary_tick if boundary_tick is None else int(boundary_tick)
        if type(bt) is not int or bt <= 0:
            raise ValueError("record_mid_replan requires positive int boundary_tick")
        if self.replan1_boundary_tick is not None and bt != self.replan1_boundary_tick:
            raise ValueError(f"record_mid_replan boundary_tick {bt} != revalidated {self.replan1_boundary_tick}")
        self.replan1_boundary_tick = bt
        self.phase2_tape_12d_f64 = tape_f64.copy()
        rep = dict(getattr(replan_result, "clearance_report", None) or {})
        self.phase2_replan_info = {
            "replan_stage": 1,
            "replan_triggered": True,
            "replan_from_measured_tower": True,
            "used_measured_pose": True,
            "replan_boundary_tick": bt,
            "replan_boundary_revalidated": bool(self.replan1_boundary_snapshot is not None),
            "phase_motion_sha256": actual_sha,
            "phase_ticks": int(tape_f64.shape[0]),
            "phase_tape_dtype": "float64",
            "stack_xy_error_mm": float(rep.get("stack_xy_error_mm", 0.0)),
            "stack_z_error_mm": float(rep.get("stack_z_error_mm", 0.0)),
            "latch_to_replan_drift": dict(self.boundary1_latch_to_replan_drift) if self.boundary1_latch_to_replan_drift else None,
        }

    def revalidate_boundary2_at_replan(self, frame: MultiObjectFrame, *, boundary_tick: int) -> MeasuredTowerSettleState:
        """Revalidate live settled 2-cube tower + concurrent Right pre-stage at exact Replan Boundary 2."""
        if not self.reset_verified or self.failure is not None:
            raise ValueError(f"Cannot revalidate Boundary 2 (reset={self.reset_verified}, failure={self.failure!r})")
        if (
            self.flags.get("boundary2_mid_settled") is not True
            or self.latched_boundary2_state is None
            or self.requested_target_xy is None
            or self.last_t_s is None
        ):
            raise ValueError("Cannot revalidate Boundary 2 before boundary2_mid_settled is latched")
        if type(boundary_tick) is not int or boundary_tick <= 0:
            raise ValueError(f"boundary_tick must be strict positive int, got {boundary_tick!r}")
        if self.replan1_boundary_tick is not None and boundary_tick <= self.replan1_boundary_tick:
            raise ValueError(f"Boundary 2 tick {boundary_tick} must exceed Boundary 1 tick {self.replan1_boundary_tick}")

        frame.validate(self.REQUIRED_OBJECTS, require_measured_kinematics=True)
        t_now = float(frame.t_s)
        if t_now < float(self.latched_boundary2_state.t_s) - 1e-6:
            raise ValueError("replan2_boundary_stale_timestamp")
        if t_now < float(self.last_t_s) - 1e-4 or (t_now - float(self.last_t_s)) > self.spec.physics_dt + 1e-4:
            raise ValueError("replan2_boundary_timestamp_gap")

        blue = np.asarray(frame.objects["BlueBaseBlock"], dtype=np.float64)
        red = np.asarray(frame.objects["RedCubeMid"], dtype=np.float64)
        green = np.asarray(frame.objects["GreenCubeTop"], dtype=np.float64)
        blue_pads = np.asarray(frame.object_pad_forces["BlueBaseBlock"], dtype=np.float64)
        red_pads = np.asarray(frame.object_pad_forces["RedCubeMid"], dtype=np.float64)
        green_pads = np.asarray(frame.object_pad_forces["GreenCubeTop"], dtype=np.float64)
        blue_tbl_n = _pair_force(frame.pair_forces, "BlueBaseBlock", "Table")
        red_blue_n = _pair_force(frame.pair_forces, "RedCubeMid", "BlueBaseBlock")
        red_tbl_n = _pair_force(frame.pair_forces, "RedCubeMid", "Table")
        min_cam_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        if min_cam_m < self.spec.wrist_cam_clearance_m:
            raise ValueError(f"replan2_boundary_camera_clip: {min_cam_m:.5f} m")
        grip_clr, ia_clr = self._kinematic_clearances(frame, left_carrying=False, right_carrying=True, cograsp_mode=False)
        if grip_clr < self.spec.gripper_table_clearance_m or ia_clr < self.spec.concurrent_inter_arm_clearance_m:
            raise ValueError(f"replan2_boundary_clearance_violation: grip={grip_clr:.4f}, ia={ia_clr:.4f}")

        b_q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in blue[3:7]))
        m_q_xyzw = wxyz_to_xyzw(tuple(float(v) for v in red[3:7]))
        fresh = MeasuredTowerSettleState(
            source="measured_physics_state",
            replan_stage=2,
            t_s=t_now,
            base_pose_xyzw=(float(blue[0]), float(blue[1]), float(blue[2]), *b_q_xyzw),
            base_lin_vel_mps=(float(blue[7]), float(blue[8]), float(blue[9])),
            base_ang_vel_rad_s=(float(blue[10]), float(blue[11]), float(blue[12])),
            base_table_force_n=float(blue_tbl_n),
            mid_pose_xyzw=(float(red[0]), float(red[1]), float(red[2]), *m_q_xyzw),
            mid_lin_vel_mps=(float(red[7]), float(red[8]), float(red[9])),
            mid_ang_vel_rad_s=(float(red[10]), float(red[11]), float(red[12])),
            mid_base_force_n=float(red_blue_n),
            mid_table_force_n=float(red_tbl_n),
            max_settled_pad_force_n=float(max(np.max(blue_pads), np.max(red_pads))),
            settle_dwell_s=float(self.max_dwell_s["s2_mid_settle"]),
            min_concurrent_inter_arm_clearance_m=float(min(self.stage2_min_concurrent_ia_m, ia_clr)),
            staging_arm="right",
            staging_arm_q_6d=tuple(float(v) for v in frame.q[1]),
            staging_arm_hold_force_n=float(np.min(green_pads[1])),
            staging_cube_z_m=float(green[2]),
            retreating_arm_q_6d=tuple(float(v) for v in frame.q[0]),
            requested_target_xy_usd=(float(self.requested_target_xy[0]), float(self.requested_target_xy[1])),
            green_spawn_side=self.green_spawn_side,
        )
        drift = check_tower_settle_freshness(self.latched_boundary2_state, fresh)
        self.measured_boundary2_state = fresh
        self.replan2_boundary_tick = int(boundary_tick)
        self.boundary2_latch_to_replan_drift = drift
        self.replan2_boundary_snapshot = {
            "t_s": t_now,
            "base_state_xyzw": np.array(
                [*fresh.base_pose_xyzw, *fresh.base_lin_vel_mps, *fresh.base_ang_vel_rad_s], dtype=np.float64
            ),
            "mid_state_xyzw": np.array(
                [*fresh.mid_pose_xyzw, *fresh.mid_lin_vel_mps, *fresh.mid_ang_vel_rad_s],  # type: ignore[misc]
                dtype=np.float64,
            ),
            "q_12": np.asarray(frame.q, dtype=np.float64).reshape(12).copy(),
            "forces": np.array(
                [
                    float(blue_tbl_n),
                    float(red_blue_n),
                    float(max(np.max(blue_pads), np.max(red_pads))),
                    float(np.min(green_pads[1])),
                    float(min_cam_m),
                ],
                dtype=np.float64,
            ),
        }
        return fresh

    def record_top_replan(self, replan_result: Any, *, boundary_tick: int | None = None) -> None:
        """Attach validated Stage-3 online replan provenance and exact float64 tape digest."""
        if getattr(replan_result, "replan_stage", None) != 2:
            raise ValueError("record_top_replan requires replan_stage == 2")
        if getattr(replan_result, "used_measured_pose", None) is not True:
            raise ValueError("record_top_replan requires used_measured_pose=True")
        if getattr(replan_result, "replan_from_measured_tower", None) is not True:
            raise ValueError("record_top_replan requires replan_from_measured_tower=True")
        tape_f64 = np.ascontiguousarray(getattr(replan_result, "phase_tape_12d"), dtype=np.float64)
        actual_sha = compute_phase2_tape_sha256(tape_f64)
        claimed_sha = str(getattr(replan_result, "phase_motion_sha256", ""))
        if claimed_sha != actual_sha:
            raise ValueError(f"record_top_replan phase_motion_sha256 mismatch: {claimed_sha!r} != {actual_sha!r}")
        bt = self.replan2_boundary_tick if boundary_tick is None else int(boundary_tick)
        if type(bt) is not int or bt <= 0:
            raise ValueError("record_top_replan requires positive int boundary_tick")
        if self.replan2_boundary_tick is not None and bt != self.replan2_boundary_tick:
            raise ValueError(f"record_top_replan boundary_tick {bt} != revalidated {self.replan2_boundary_tick}")
        self.replan2_boundary_tick = bt
        self.phase3_tape_12d_f64 = tape_f64.copy()
        rep = dict(getattr(replan_result, "clearance_report", None) or {})
        self.phase3_replan_info = {
            "replan_stage": 2,
            "replan_triggered": True,
            "replan_from_measured_tower": True,
            "used_measured_pose": True,
            "replan_boundary_tick": bt,
            "replan_boundary_revalidated": bool(self.replan2_boundary_snapshot is not None),
            "phase_motion_sha256": actual_sha,
            "phase_ticks": int(tape_f64.shape[0]),
            "phase_tape_dtype": "float64",
            "stack_xy_error_mm": float(rep.get("stack_xy_error_mm", 0.0)),
            "stack_z_error_mm": float(rep.get("stack_z_error_mm", 0.0)),
            "latch_to_replan_drift": dict(self.boundary2_latch_to_replan_drift) if self.boundary2_latch_to_replan_drift else None,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "reset_verified": bool(self.reset_verified),
            "terminal_phase": self.phase,
            "elapsed_s": float(self.elapsed_s),
            "green_spawn_side": self.green_spawn_side,
            "cross_side_handover_detected": bool(self.cross_side_handover_detected),
            "stage1_concurrent_overlap_s": float(self.stage1_concurrent_overlap_s),
            "stage2_concurrent_overlap_s": float(self.stage2_concurrent_overlap_s),
            "stage3_dual_retreat_overlap_s": float(self.stage3_dual_retreat_overlap_s),
            "max_dwell_s": {k: float(v) for k, v in self.max_dwell_s.items()},
            "min_wrist_cam_clearance_m": (
                float(self.min_wrist_cam_clearance_m) if np.isfinite(self.min_wrist_cam_clearance_m) else None
            ),
            "min_gripper_table_clearance_m": (
                float(self.min_gripper_table_clearance_m) if np.isfinite(self.min_gripper_table_clearance_m) else None
            ),
            "min_inter_arm_clearance_m": (
                float(self.min_inter_arm_clearance_m) if np.isfinite(self.min_inter_arm_clearance_m) else None
            ),
            "min_concurrent_inter_arm_clearance_m": (
                float(self.min_concurrent_inter_arm_clearance_m)
                if np.isfinite(self.min_concurrent_inter_arm_clearance_m)
                else None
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
            "measured_boundary1_state": (
                self.measured_boundary1_state.to_dict() if self.measured_boundary1_state is not None else None
            ),
            "replan1_boundary_tick": self.replan1_boundary_tick,
            "replan1_boundary_revalidated": bool(self.replan1_boundary_snapshot is not None),
            "phase2_replan": dict(self.phase2_replan_info) if self.phase2_replan_info is not None else None,
            "measured_boundary2_state": (
                self.measured_boundary2_state.to_dict() if self.measured_boundary2_state is not None else None
            ),
            "replan2_boundary_tick": self.replan2_boundary_tick,
            "replan2_boundary_revalidated": bool(self.replan2_boundary_snapshot is not None),
            "phase3_replan": dict(self.phase3_replan_info) if self.phase3_replan_info is not None else None,
        }


__all__ = [
    "CooperativeBimanualStackEvalSpec",
    "CooperativeBimanualStackTaskEvaluator",
]
