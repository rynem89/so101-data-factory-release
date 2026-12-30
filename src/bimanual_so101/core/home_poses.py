"""Separately versioned SO-101 starting/return home-pose registry and opt-in evaluator.

All pure-CPU preset definitions, JSON parity checks, and ``HomePoseTaskEvaluator``
import cleanly without Kit, Isaac Lab, or PyTorch. ``home_zero_v1`` (q=0) remains
the default everywhere so legacy datasets, checkpoints, and baselines stay intact.
Protected files (``scene.py``, ``ppo_handover_env.py``, ``handover_mdp.py``,
``benchmark_core.py``, etc.) are never modified.
"""

from __future__ import annotations

from .paths import HOME_POSE_PRESETS_JSON_PATH

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .benchmark_core import TaskEvaluator, TaskSpec
from .so101_model import JOINT_NAMES

HOME_POSE_PRESET_ZERO: str = "home_zero_v1"
HOME_POSE_PRESET_FOLDED: str = "folded_home_v1"
DEFAULT_HOME_POSE_PRESET: str = HOME_POSE_PRESET_ZERO
VALID_HOME_POSE_PRESETS: tuple[str, ...] = (
    HOME_POSE_PRESET_ZERO,
    HOME_POSE_PRESET_FOLDED,
)

DEFAULT_HOME_POSE_PRESETS_JSON: Path = (
    HOME_POSE_PRESETS_JSON_PATH
)

# Bit-exact mirror of configs/home_pose_presets.json and schedulegen.home_poses
# (0.000e+00 floating-point parity).
HOME_POSE_PRESETS: dict[str, dict[str, Any]] = {
    HOME_POSE_PRESET_ZERO: {
        "name": HOME_POSE_PRESET_ZERO,
        "display_name": "Legacy Zero Home (Default)",
        "description": (
            "Legacy q=0 starting and return home pose (default everywhere for "
            "backward compatibility with existing datasets, checkpoints, and baselines)."
        ),
        "q_left_rad": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "q_right_rad": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "return_jaw_rad": 0.7853981633974483,
        "unfold_via_rad": None,
        "timing_profile": {
            "name": "home_zero_v1",
            "max_plan_steps": 850,
            "strict_max_steps": 900,
            "realworld_max_steps": 1500,
        },
    },
    HOME_POSE_PRESET_FOLDED: {
        "name": HOME_POSE_PRESET_FOLDED,
        "display_name": "Compact Folded-Back Home (v1)",
        "description": (
            "Symmetric compact folded-back starting and return home pose clearing "
            "t=0 tabletop sightlines with >= 0.165 rad joint-limit margin, >= 8.8 mm "
            "self clearance, >= 29.4 mm non-wrist camera_mount clearance, and >= 23.3 mm "
            "table clearance."
        ),
        "q_left_rad": (0.0, -1.58, 1.46, 1.1, 0.0, 0.0),
        "q_right_rad": (0.0, -1.58, 1.46, 1.1, 0.0, 0.0),
        "return_jaw_rad": 0.0,
        "unfold_via_rad": (0.0, -0.7, 0.65, 0.35, 0.0, 0.7853981633974483),
        "timing_profile": {
            "name": "folded_v1",
            "max_plan_steps": 1000,
            "strict_max_steps": 1050,
            "realworld_max_steps": 1650,
        },
    },
}


def validate_home_pose_preset(name: str | None) -> str:
    """Validate and return a canonical home-pose preset name (None -> default)."""
    if name is None or not str(name).strip():
        return DEFAULT_HOME_POSE_PRESET
    key = str(name).strip()
    if key not in HOME_POSE_PRESETS:
        raise ValueError(
            f"Unsupported home_pose_preset {key!r}; expected one of {VALID_HOME_POSE_PRESETS}"
        )
    return key


def resolve_home_pose_preset(name: str | None = None) -> dict[str, Any]:
    """Return a deep copy of the named home-pose preset definition."""
    key = validate_home_pose_preset(name)
    return copy.deepcopy(HOME_POSE_PRESETS[key])


def home_pose_q_2x6(name: str | None = None) -> np.ndarray:
    """Return shape ``(2, 6)`` float64 array ``[q_left, q_right]`` (rad)."""
    spec = resolve_home_pose_preset(name)
    return np.stack(
        [
            np.asarray(spec["q_left_rad"], dtype=np.float64),
            np.asarray(spec["q_right_rad"], dtype=np.float64),
        ],
        axis=0,
    )


def home_pose_unfold_via_6(name: str | None = None) -> np.ndarray | None:
    """Return optional shape ``(6,)`` unfold/refold clearance waypoint (rad), or None."""
    spec = resolve_home_pose_preset(name)
    via = spec.get("unfold_via_rad")
    if via is None:
        return None
    return np.asarray(via, dtype=np.float64).copy()


def home_pose_return_jaw_rad(name: str | None = None) -> float:
    """Return target jaw angle (rad) held during return/dwell at the home pose."""
    spec = resolve_home_pose_preset(name)
    return float(spec["return_jaw_rad"])


def resolve_home_timing_profile(name: str | None = None) -> dict[str, Any]:
    """Return a copy of the timing profile dict for ``name``."""
    spec = resolve_home_pose_preset(name)
    return copy.deepcopy(spec["timing_profile"])


def load_home_pose_presets_library(
    json_path: str | Path | None = None,
    *,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Load ``configs/home_pose_presets.json`` and optionally enforce 0.000e+00 parity."""
    path = DEFAULT_HOME_POSE_PRESETS_JSON if json_path is None else Path(json_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if verify_parity:
        if raw.get("default_home_pose_preset") != DEFAULT_HOME_POSE_PRESET:
            raise AssertionError(
                f"default_home_pose_preset mismatch: {raw.get('default_home_pose_preset')!r} "
                f"!= {DEFAULT_HOME_POSE_PRESET!r}"
            )
        if tuple(raw.get("valid_home_pose_presets", ())) != VALID_HOME_POSE_PRESETS:
            raise AssertionError(
                f"valid_home_pose_presets mismatch: {raw.get('valid_home_pose_presets')!r} "
                f"!= {VALID_HOME_POSE_PRESETS!r}"
            )
        for pname, ref in HOME_POSE_PRESETS.items():
            cur = raw["home_pose_presets"][pname]
            for fk in ("q_left_rad", "q_right_rad"):
                if not np.array_equal(
                    np.asarray(ref[fk], dtype=np.float64),
                    np.asarray(cur[fk], dtype=np.float64),
                ):
                    raise AssertionError(f"Parity drift in {pname}.{fk}: {cur[fk]} != {ref[fk]}")
            if not math.isclose(
                float(ref["return_jaw_rad"]),
                float(cur["return_jaw_rad"]),
                rel_tol=0.0,
                abs_tol=0.0,
            ):
                raise AssertionError(f"Parity drift in {pname}.return_jaw_rad")
            if ref["unfold_via_rad"] is None:
                if cur["unfold_via_rad"] is not None:
                    raise AssertionError(f"Expected None unfold_via_rad in {pname}")
            else:
                if cur["unfold_via_rad"] is None or not np.array_equal(
                    np.asarray(ref["unfold_via_rad"], dtype=np.float64),
                    np.asarray(cur["unfold_via_rad"], dtype=np.float64),
                ):
                    raise AssertionError(f"Parity drift in {pname}.unfold_via_rad")
            if cur["timing_profile"] != ref["timing_profile"]:
                raise AssertionError(
                    f"Parity drift in {pname}.timing_profile: "
                    f"{cur['timing_profile']} != {ref['timing_profile']}"
                )
    return raw


def apply_home_pose_preset_to_env_cfg(env_cfg: Any, home_pose_preset: str | None) -> str:
    """Apply opt-in home-pose ``init_state.joint_pos`` to ``env_cfg`` before ``gym.make``.

    No-op for ``home_zero_v1`` so legacy ``scene.py`` behavior stays untouched.
    """
    key = validate_home_pose_preset(home_pose_preset)
    if key == HOME_POSE_PRESET_ZERO:
        return key
    q_2x6 = home_pose_q_2x6(key)
    for arm_idx, attr in ((0, "left_arm"), (1, "right_arm")):
        robot_cfg = getattr(env_cfg.scene, attr)
        robot_cfg.init_state.joint_pos = {
            jname: float(q_2x6[arm_idx, j_i]) for j_i, jname in enumerate(JOINT_NAMES)
        }
        robot_cfg.init_state.joint_vel = {".*": 0.0}
    return key


def configure_env_for_home_pose(base: Any, home_pose_preset: str | None) -> str:
    """Configure live ``BimanualHandoverEnv`` instance for an opt-in home pose.

    Updates phase-0 reset joints/targets and attaches ``_home_pose_offset_2x6``
    (with jaw column ``[:, :, 5] == 0.0`` so slip jaw-angle gates remain unshifted)
    without modifying any protected source file.
    """
    import torch

    key = validate_home_pose_preset(home_pose_preset)
    base.home_pose_preset = key
    if key == HOME_POSE_PRESET_ZERO:
        base._home_pose_offset_2x6 = None
        return key

    q_2x6 = home_pose_q_2x6(key)
    q_t = torch.as_tensor(q_2x6, dtype=torch.float32, device=base.device)
    if hasattr(base, "_q_left_home"):
        base._q_left_home = (
            q_t[0].unsqueeze(0).expand_as(base._q_left_home).clone()
            if getattr(base._q_left_home, "ndim", 1) == 2
            else q_t[0].clone()
        )
    if hasattr(base, "_q_right_home"):
        base._q_right_home = (
            q_t[1].unsqueeze(0).expand_as(base._q_right_home).clone()
            if getattr(base._q_right_home, "ndim", 1) == 2
            else q_t[1].clone()
        )
    if hasattr(base, "_phase_joint_pos"):
        base._phase_joint_pos[0].copy_(q_t)
    if hasattr(base, "_phase_joint_target"):
        base._phase_joint_target[0].copy_(q_t)

    off = np.zeros((2, 6), dtype=np.float32)
    off[:, :5] = q_2x6[:, :5].astype(np.float32)
    base._home_pose_offset_2x6 = torch.as_tensor(off, dtype=torch.float32, device=base.device)
    return key


class HomePoseTaskEvaluator:
    """TaskEvaluator parameterized by opt-in ``home_pose_preset`` (zero-diff on ``benchmark_core.py``).

    When ``home_pose_preset == "home_zero_v1"``, delegates directly to
    ``benchmark_core.TaskEvaluator``. For ``folded_home_v1``, checks exact
    ``< 1.0 deg`` reset pose and ``< 3.0 deg`` 180-tick retreat dwell relative to
    ``q_home_2x5`` while preserving EVERY contact, limit, speed, effort, slip,
    lift, handover, and bin-containment rule bit-for-bit.
    """

    def __init__(
        self,
        limits: Sequence[Sequence[float]] | np.ndarray,
        adjacent: Any,
        spec: TaskSpec = TaskSpec(),
        *,
        home_pose_preset: str = DEFAULT_HOME_POSE_PRESET,
        home_q_2x5: np.ndarray | None = None,
    ) -> None:
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        if home_q_2x5 is not None:
            q5 = np.asarray(home_q_2x5, dtype=np.float64)
            if q5.shape != (2, 5) or not np.isfinite(q5).all():
                raise ValueError(f"Expected finite (2, 5) home_q_2x5, got shape {q5.shape}")
            self.home_q_2x5 = q5.copy()
        else:
            self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.limits = np.asarray(limits)
        self.adjacent = set(adjacent)
        self.spec = spec
        self._delegate = (
            TaskEvaluator(self.limits, self.adjacent, spec=self.spec)
            if (self.home_pose_preset == HOME_POSE_PRESET_ZERO and np.all(self.home_q_2x5 == 0.0))
            else None
        )
        if self._delegate is None:
            self.reset_state()

    def reset_state(self) -> None:
        if self._delegate is not None:
            self._delegate.reset_state()
            return
        self.reset_verified = False
        self.flags = dict(pickup=False, lift=False, handover=False, placement=False)
        self.dwell = dict(lift=0.0, handover=0.0, placement=0.0)
        self.failure: str | None = None
        self.elapsed_s = 0.0
        self.max_speed = 0.0
        self.max_effort = 0.0
        self.max_tracking_mm = np.zeros(2)
        self.max_tracking_deg = np.zeros(2)
        self.max_acceleration = 0.0
        self.max_jerk = 0.0
        self.previous_qd: np.ndarray | None = None
        self.previous_acceleration: np.ndarray | None = None
        self.slip_reference: dict[int, np.ndarray] = {}
        self.max_slip_mm = np.zeros(2)
        self.max_slip_deg = np.zeros(2)
        self.collision_violations = 0
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    @property
    def success(self) -> bool:
        if self._delegate is not None:
            return bool(self._delegate.success)
        return bool(self.reset_verified and self.failure is None and all(self.flags.values()))

    def reset(
        self,
        frame: Any,
        expected_xy: tuple[float, float] | Sequence[float],
        expected_quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        if self._delegate is not None:
            self._delegate.reset(frame, expected_xy, expected_quaternion=expected_quaternion)
            self.reset_verified = self._delegate.reset_verified
            self.reset_metrics = dict(self._delegate.reset_metrics)
            self.flags = dict(self._delegate.flags)
            self.dwell = dict(self._delegate.dwell)
            self.failure = self._delegate.failure
            return
        try:
            frame.validate()
            if (
                np.shape(expected_xy) != (2,)
                or np.shape(expected_quaternion) != (4,)
                or not np.isfinite(expected_xy).all()
                or not np.isfinite(expected_quaternion).all()
            ):
                raise ValueError("Invalid expected reset pose")
            if abs(np.linalg.norm(expected_quaternion) - 1) > 1e-5:
                raise ValueError("Invalid expected reset quaternion")
        except ValueError as exc:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError("Independent reset prerequisite failed: " + str(exc)) from exc
        position_error = np.linalg.norm(frame.cube[:3] - np.r_[expected_xy, 0.02])
        angle = Rotation.from_matrix(
            Rotation.from_quat(np.roll(expected_quaternion, -1)).as_matrix().T
            @ frame.cube_pose()[:3, :3]
        ).magnitude()
        home_err_rad = float(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))
        self.reset_metrics = dict(
            cube_m=frame.cube[:3].tolist(),
            cube_quaternion_wxyz=frame.cube[3:7].tolist(),
            position_error_mm=float(position_error * 1000.0),
            orientation_error_deg=float(np.rad2deg(angle)),
            home_pose_preset=self.home_pose_preset,
            home_joint_error_deg=float(np.rad2deg(home_err_rad)),
        )
        if (
            position_error > 0.0001
            or home_err_rad > np.deg2rad(1.0)
            or np.linalg.norm(frame.cube[7:10]) > 0.025
            or np.linalg.norm(frame.cube[10:13]) > 0.1
            or np.max(np.abs(frame.qd)) > 0.025
            or np.max(frame.pads) >= self.spec.contact_N
            or np.max(frame.environment[1:]) >= self.spec.contact_N
            or angle > np.deg2rad(0.1)
            or not 0.3 < frame.environment[0] < 0.7
        ):
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError("Independent reset pose, velocity or weight prerequisite failed")
        metrics = dict(self.reset_metrics)
        self.reset_state()
        self.reset_metrics = metrics
        self.reset_verified = True
        self.initial_cube = frame.cube[:3].copy()

    def update(self, frame: Any) -> None:
        if self._delegate is not None:
            self._delegate.update(frame)
            self.flags = dict(self._delegate.flags)
            self.dwell = dict(self._delegate.dwell)
            self.failure = self._delegate.failure
            return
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
        if abs(np.linalg.norm(frame.cube[3:7]) - 1) > 1e-3:
            self._fail("invalid_cube_quaternion")
            return
        self.max_speed = max(self.max_speed, float(np.abs(frame.qd).max()))
        self.max_effort = max(self.max_effort, float(np.abs(frame.effort).max()))
        if (
            self.max_speed > self.spec.speed_limit_rad_s + 0.05
            or self.max_effort > self.spec.effort_limit_Nm + 0.05
        ):
            self._fail("actuator_limit")
        if np.any(frame.q < self.limits[:, 0] - 0.001) or np.any(
            frame.q > self.limits[:, 1] + 0.001
        ):
            self._fail("joint_position_limit")
        if self.previous_qd is not None:
            acceleration = (frame.qd - self.previous_qd) / dt
            self.max_acceleration = max(self.max_acceleration, float(np.abs(acceleration).max()))
            if self.previous_acceleration is not None:
                self.max_jerk = max(
                    self.max_jerk,
                    float(np.abs((acceleration - self.previous_acceleration) / dt).max()),
                )
            self.previous_acceleration = acceleration
        self.previous_qd = frame.qd.copy()
        self.max_tracking_mm = np.maximum(
            self.max_tracking_mm,
            np.linalg.norm(frame.tcp[:, :3, 3] - frame.desired_tcp[:, :3, 3], axis=1) * 1000.0,
        )
        self.max_tracking_deg = np.maximum(
            self.max_tracking_deg,
            np.rad2deg(np.abs(frame.q[:, :5] - frame.target[:, :5]).max(axis=1)),
        )

        # Identical allowed contact rules as benchmark_core.TaskEvaluator.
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
        released_at_bin = inside_xy and np.max(frame.pads) < self.spec.contact_N
        if (
            self.flags["lift"]
            and np.max(frame.environment) >= self.spec.contact_N
            and not released_at_bin
        ):
            self._fail("carried_object_environment_contact")
        if frame.cube[2] < -0.02:
            self._fail("object_fell_off_table")

        left_support = min(frame.pads[0]) >= self.spec.contact_N
        right_support = min(frame.pads[1]) >= self.spec.contact_N
        lifted = frame.cube[2] >= 0.06 and left_support
        self.dwell["lift"] = self.dwell["lift"] + dt if lifted else 0.0
        if self.dwell["lift"] + 1e-9 >= self.spec.hold_s:
            self.flags["pickup"] = self.flags["lift"] = True
        received = (
            self.flags["lift"]
            and frame.cube[2] >= 0.15
            and right_support
            and max(frame.pads[0]) < 0.05
        )
        self.dwell["handover"] = self.dwell["handover"] + dt if received else 0.0
        if self.dwell["handover"] + 1e-9 >= self.spec.hold_s:
            self.flags["handover"] = True
        contained = inside_xy and vertices[:, 2].min() >= 0.009 and vertices[:, 2].max() <= 0.085
        arms_retreated = bool(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)) < np.deg2rad(3.0))
        resting = (
            contained
            and 0.3 < frame.environment[1] < 0.7
            and np.linalg.norm(frame.cube[7:10]) < 0.01
            and np.linalg.norm(frame.cube[10:13]) < 0.1
            and np.max(frame.pads) < 0.05
            and arms_retreated
        )
        self.dwell["placement"] = (
            self.dwell["placement"] + dt if resting and self.flags["handover"] else 0.0
        )
        if self.dwell["placement"] + 1e-9 >= self.spec.hold_s:
            self.flags["placement"] = True
        for side, enabled in enumerate((self.flags["lift"], self.flags["handover"])):
            sole_support = min(frame.pads[side]) >= 0.05 and min(frame.pads[1 - side]) < 0.05
            if enabled and sole_support and frame.q[side, -1] < np.deg2rad(35):
                local = np.linalg.inv(frame.tcp[side]) @ frame.cube_pose()
                reference = self.slip_reference.setdefault(side, local)
                self.max_slip_mm[side] = max(
                    self.max_slip_mm[side],
                    np.linalg.norm(local[:3, 3] - reference[:3, 3]) * 1000.0,
                )
                self.max_slip_deg[side] = max(
                    self.max_slip_deg[side],
                    np.rad2deg(
                        Rotation.from_matrix(reference[:3, :3].T @ local[:3, :3]).magnitude()
                    ),
                )
                if self.max_slip_mm[side] > 5 or self.max_slip_deg[side] > 10:
                    self._fail("stable_grasp_slip")
        if self.elapsed_s >= self.spec.timeout_s and not self.success:
            self._fail("timeout")

    def report(self) -> dict[str, Any]:
        if self._delegate is not None:
            rep = self._delegate.report()
            rep["home_pose_preset"] = self.home_pose_preset
            return rep
        return dict(
            success=self.success,
            reset_verified=self.reset_verified,
            stages=dict(self.flags),
            failure=self.failure,
            reset=dict(self.reset_metrics),
            home_pose_preset=self.home_pose_preset,
            elapsed_s=self.elapsed_s,
            collision_violations=self.collision_violations,
            max_joint_speed_rad_s=self.max_speed,
            max_effort_Nm=self.max_effort,
            max_tcp_tracking_mm=self.max_tracking_mm.tolist(),
            max_joint_tracking_deg=self.max_tracking_deg.tolist(),
            max_acceleration_rad_s2=self.max_acceleration,
            max_jerk_rad_s3=self.max_jerk,
            acceleration_jerk_limits=(
                "Not authored in this USD/actuator configuration; measured, not certified"
            ),
            max_stable_grasp_slip_mm=self.max_slip_mm.tolist(),
            max_stable_grasp_rotation_deg=self.max_slip_deg.tolist(),
        )


__all__ = [
    "DEFAULT_HOME_POSE_PRESET",
    "DEFAULT_HOME_POSE_PRESETS_JSON",
    "HOME_POSE_PRESETS",
    "HOME_POSE_PRESET_FOLDED",
    "HOME_POSE_PRESET_ZERO",
    "HomePoseTaskEvaluator",
    "VALID_HOME_POSE_PRESETS",
    "apply_home_pose_preset_to_env_cfg",
    "configure_env_for_home_pose",
    "home_pose_q_2x6",
    "home_pose_return_jaw_rad",
    "home_pose_unfold_via_6",
    "load_home_pose_presets_library",
    "resolve_home_pose_preset",
    "resolve_home_timing_profile",
    "validate_home_pose_preset",
]
