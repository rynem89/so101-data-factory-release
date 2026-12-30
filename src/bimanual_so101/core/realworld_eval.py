"""Relaxed real-world-style simulation task evaluator (``real_world_v1``).

Pure-CPU 60 Hz evaluator operating on ``bimanual_so101.core.benchmark_core.Frame``.
Logs minor in-jaw slip (> 5 mm / > 10 deg) without instant-killing while keeping all
hard physical safety stops intact (forbidden collisions, camera clip, joint/effort/nonfinite
guards, and actual carried-object environment contact / drops). Certifies ``real_world_passed``
when the cube is lifted, handed over, released cleanly, and resting stably in the basket for
>= 30 physics ticks (0.5 s). Home retreat (< 3.0 deg for 180 ticks = 3.0 s) is recorded as
``retreat_bonus``.

Simulation-only evaluator — never claims physical robot results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .benchmark_core import Frame, TaskEvaluator, TaskSpec
from .home_poses import (
    DEFAULT_HOME_POSE_PRESET,
    HOME_POSE_PRESET_ZERO,
    HomePoseTaskEvaluator,
    home_pose_q_2x6,
    validate_home_pose_preset,
)

_ACTUAL_DROP_FAILURES = frozenset(
    ("carried_object_environment_contact", "object_fell_off_table")
)
_STRICT_SLIP_FAILURES = frozenset(
    ("stable_grasp_slip", "carried_object_environment_contact", "object_fell_off_table")
)


def _map_strict_failure_reason(failure: str | None) -> str:
    if failure is None:
        return "timeout"
    if failure in _STRICT_SLIP_FAILURES:
        return "slip"
    if failure == "wrist_camera_clearance_clip":
        return "camera_clip"
    if failure.startswith("forbidden_contact:"):
        return "forbidden"
    return "guard"


class RealWorldTaskEvaluator:
    """Pure-CPU 60 Hz evaluator implementing ``real_world_v1`` on ``benchmark_core.Frame``."""

    def __init__(
        self,
        limits: np.ndarray,
        adjacent: Any,
        *,
        basket_settle_ticks: int = 30,
        retreat_dwell_ticks: int = 180,
        spec: TaskSpec = TaskSpec(),
        home_pose_preset: str = DEFAULT_HOME_POSE_PRESET,
    ) -> None:
        if basket_settle_ticks <= 0 or retreat_dwell_ticks <= 0:
            raise ValueError("basket_settle_ticks and retreat_dwell_ticks must be > 0")
        self.limits = np.asarray(limits, dtype=np.float64)
        self.adjacent = set(adjacent)
        self.spec = spec
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.req_basket_settle_ticks = int(basket_settle_ticks)
        self.req_retreat_dwell_ticks = int(retreat_dwell_ticks)
        self.req_hold_ticks = int(round(self.spec.hold_s / self.spec.physics_dt))
        self.reset_state()

    def reset_state(self) -> None:
        self.reset_verified = False
        self.flags = {
            "pickup": False,
            "lift": False,
            "handover": False,
            "basket_settled": False,
            "retreat_bonus": False,
        }
        self.lift_ticks = 0
        self.handover_ticks = 0
        self.basket_settle_ticks = 0
        self.max_basket_settle_ticks = 0
        self.retreat_dwell_ticks = 0
        self.max_retreat_dwell_ticks = 0
        self.final_contained_in_bin = False
        self.final_no_pad = False
        self.failure: str | None = None
        self.elapsed_s = 0.0
        self.max_speed = 0.0
        self.max_effort = 0.0
        self.collision_violations = 0
        self.slip_reference: dict[int, np.ndarray] = {}
        self.max_slip_mm = np.zeros(2, dtype=np.float64)
        self.max_slip_deg = np.zeros(2, dtype=np.float64)
        self.strict_slip_exceeded = False
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    def reset(
        self,
        frame: Frame,
        expected_xy: tuple[float, float],
        expected_quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        checker = (
            TaskEvaluator(self.limits, self.adjacent, spec=self.spec)
            if self.home_pose_preset == HOME_POSE_PRESET_ZERO
            else HomePoseTaskEvaluator(
                self.limits,
                self.adjacent,
                spec=self.spec,
                home_pose_preset=self.home_pose_preset,
            )
        )
        try:
            checker.reset(frame, expected_xy, expected_quaternion=expected_quaternion)
        except RuntimeError:
            self.reset_state()
            self._fail("invalid_reset")
            raise
        self.reset_state()
        self.reset_metrics = dict(checker.reset_metrics)
        self.reset_verified = True

    def update(self, frame: Frame, *, camera_clip: bool = False) -> None:
        if self.failure is not None:
            return
        if not self.reset_verified:
            self._fail("reset_required")
            return
        try:
            frame.validate()
        except ValueError as exc:
            self._fail(str(exc))
            return

        dt = self.spec.physics_dt
        self.elapsed_s += dt
        arrays = (
            frame.cube,
            frame.q,
            frame.qd,
            frame.target,
            frame.effort,
            frame.gravity,
            frame.tcp,
            frame.desired_tcp,
            frame.wrist,
            frame.pads,
            frame.environment,
        )
        if not all(np.isfinite(a).all() for a in arrays) or not all(
            np.isfinite(force) for _, _, force in frame.contacts
        ):
            self._fail("nonfinite_physics_observation")
            return
        if abs(float(np.linalg.norm(frame.cube[3:7])) - 1.0) > 1e-3:
            self._fail("invalid_cube_quaternion")
            return

        self.max_speed = max(self.max_speed, float(np.abs(frame.qd).max()))
        self.max_effort = max(self.max_effort, float(np.abs(frame.effort).max()))
        if (
            self.max_speed > self.spec.speed_limit_rad_s
            or self.max_effort > self.spec.effort_limit_Nm + 0.05
        ):
            self._fail("actuator_limit")
        if np.any(frame.q < self.limits[:, 0] - 0.001) or np.any(
            frame.q > self.limits[:, 1] + 0.001
        ):
            self._fail("joint_position_limit")
        if camera_clip:
            self._fail("wrist_camera_clearance_clip")

        # Hard forbidden robot collisions remain 100% intact.
        for source, target, force in frame.contacts:
            if force < self.spec.contact_N or source == target:
                continue
            side, body = source.split("/")
            allowed = target == "table" and body == "base"
            if "/" in target:
                other_side, other_body = target.split("/")
                allowed |= side == other_side and frozenset((body, other_body)) in self.adjacent
            if target == "cube" and body in ("gripper", "jaw"):
                allowed |= (side == "left" and not self.flags["handover"]) or (
                    side == "right" and self.flags["lift"]
                )
            if not allowed:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{source}:{target}")

        vertices = frame.cube_vertices()
        inside_xy = bool(
            np.all(vertices[:, :2].min(0) >= [0.27, -0.11])
            and np.all(vertices[:, :2].max(0) <= [0.41, 0.03])
        )
        no_pad = bool(np.max(frame.pads) < self.spec.contact_N)
        released_at_bin = inside_xy and no_pad
        if (
            self.flags["lift"]
            and float(np.max(frame.environment)) >= self.spec.contact_N
            and not released_at_bin
        ):
            self._fail("carried_object_environment_contact")
        if float(frame.cube[2]) < -0.02:
            self._fail("object_fell_off_table")

        left_support = float(np.min(frame.pads[0])) >= self.spec.contact_N
        right_support = float(np.min(frame.pads[1])) >= self.spec.contact_N
        lifted = float(frame.cube[2]) >= 0.06 and left_support
        self.lift_ticks = self.lift_ticks + 1 if lifted else 0
        if self.lift_ticks >= self.req_hold_ticks:
            self.flags["pickup"] = self.flags["lift"] = True

        received = (
            self.flags["lift"]
            and float(frame.cube[2]) >= 0.15
            and right_support
            and float(np.max(frame.pads[0])) < self.spec.contact_N
        )
        self.handover_ticks = self.handover_ticks + 1 if received else 0
        if self.handover_ticks >= self.req_hold_ticks:
            self.flags["handover"] = True

        # Track relative in-jaw grasp slip without failing.
        for side, enabled in enumerate((self.flags["lift"], self.flags["handover"])):
            sole_support = (
                float(np.min(frame.pads[side])) >= self.spec.contact_N
                and float(np.min(frame.pads[1 - side])) < self.spec.contact_N
            )
            if enabled and sole_support and float(frame.q[side, -1]) < np.deg2rad(35.0):
                local = np.linalg.inv(frame.tcp[side]) @ frame.cube_pose()
                reference = self.slip_reference.setdefault(side, local)
                slip_mm = float(np.linalg.norm(local[:3, 3] - reference[:3, 3]) * 1000.0)
                slip_deg = float(
                    np.rad2deg(
                        Rotation.from_matrix(reference[:3, :3].T @ local[:3, :3]).magnitude()
                    )
                )
                self.max_slip_mm[side] = max(self.max_slip_mm[side], slip_mm)
                self.max_slip_deg[side] = max(self.max_slip_deg[side], slip_deg)
                if self.max_slip_mm[side] > 5.0 or self.max_slip_deg[side] > 10.0:
                    self.strict_slip_exceeded = True

        contained = bool(
            inside_xy and float(vertices[:, 2].min()) >= 0.009 and float(vertices[:, 2].max()) <= 0.085
        )
        resting_in_bin = bool(
            self.flags["handover"]
            and contained
            and (0.3 < float(frame.environment[1]) < 0.7)
            and float(np.linalg.norm(frame.cube[7:10])) < 0.01
            and float(np.linalg.norm(frame.cube[10:13])) < 0.1
            and no_pad
        )
        if self.failure is None:
            self.final_contained_in_bin = contained
            self.final_no_pad = no_pad
            self.basket_settle_ticks = self.basket_settle_ticks + 1 if resting_in_bin else 0
            self.max_basket_settle_ticks = max(
                self.max_basket_settle_ticks, self.basket_settle_ticks
            )
            if self.basket_settle_ticks >= self.req_basket_settle_ticks:
                self.flags["basket_settled"] = True

            arms_retreated = bool(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)) < np.deg2rad(3.0))
            self.retreat_dwell_ticks = (
                self.retreat_dwell_ticks + 1 if (resting_in_bin and arms_retreated) else 0
            )
            self.max_retreat_dwell_ticks = max(
                self.max_retreat_dwell_ticks, self.retreat_dwell_ticks
            )
            if self.retreat_dwell_ticks >= self.req_retreat_dwell_ticks:
                self.flags["retreat_bonus"] = True

    def report(self) -> dict[str, Any]:
        real_world_passed = bool(
            self.reset_verified
            and self.failure is None
            and self.flags["lift"]
            and self.flags["handover"]
            and self.flags["basket_settled"]
            and self.final_contained_in_bin
            and self.final_no_pad
        )
        retreat_bonus = bool(real_world_passed and self.flags["retreat_bonus"])
        actual_drop = bool(self.failure in _ACTUAL_DROP_FAILURES)
        collision_or_guard = bool(self.failure is not None and not actual_drop)
        minor_slip_retained_no_drop = bool(self.strict_slip_exceeded and not actual_drop)
        minor_slip_retained_and_placed = bool(self.strict_slip_exceeded and real_world_passed)

        if retreat_bonus:
            rw_reason = "success_with_retreat"
        elif real_world_passed:
            rw_reason = "success_placed"
        elif actual_drop:
            rw_reason = "drop"
        elif self.failure == "wrist_camera_clearance_clip":
            rw_reason = "camera_clip"
        elif self.failure is not None and self.failure.startswith("forbidden_contact:"):
            rw_reason = "forbidden"
        elif self.failure is not None:
            rw_reason = "guard"
        else:
            rw_reason = "timeout"

        return {
            "real_world_passed": real_world_passed,
            "retreat_bonus": retreat_bonus,
            "rw_reason": rw_reason,
            "failure": self.failure,
            "reset_verified": self.reset_verified,
            "reset": dict(self.reset_metrics),
            "stages": dict(self.flags),
            "actual_drop": actual_drop,
            "collision_or_guard": collision_or_guard,
            "strict_slip_exceeded": bool(self.strict_slip_exceeded),
            "minor_slip_retained_no_drop": minor_slip_retained_no_drop,
            "minor_slip_retained_and_placed": minor_slip_retained_and_placed,
            "basket_settle_ticks": int(self.basket_settle_ticks),
            "max_basket_settle_ticks": int(self.max_basket_settle_ticks),
            "retreat_dwell_ticks": int(self.retreat_dwell_ticks),
            "max_retreat_dwell_ticks": int(self.max_retreat_dwell_ticks),
            "final_contained_in_bin": bool(self.final_contained_in_bin),
            "final_no_pad": bool(self.final_no_pad),
            "elapsed_s": float(self.elapsed_s),
            "collision_violations": int(self.collision_violations),
            "max_joint_speed_rad_s": float(self.max_speed),
            "max_effort_Nm": float(self.max_effort),
            "max_stable_grasp_slip_mm": [float(x) for x in self.max_slip_mm.tolist()],
            "max_stable_grasp_rotation_deg": [float(x) for x in self.max_slip_deg.tolist()],
        }

__all__ = ["RealWorldTaskEvaluator", "_map_strict_failure_reason"]
