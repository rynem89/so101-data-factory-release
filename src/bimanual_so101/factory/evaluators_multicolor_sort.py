"""Strict 60 Hz native physics evaluator for ``multicolor_cube_sort_v1``.

Built directly on ``bimanual_so101.factory.task_evaluators.MultiObjectFrame`` and
its quaternion/contact helpers. Evaluates strictly from measured physics frames
with ``require_measured_kinematics=True`` (rejecting identity TCPs, zero wrist
vectors, missing camera clearance, or non-monotonic 60 Hz timestamps).

Enforces:
  - Every target cube lifted and settled on a face inside its prompt-assigned bin
  - Zero wrong-bin contact or wrong-bin placement
  - Zero distractor displacement (> 15 mm or > 20 deg) or contact (>= 0.05 N)
  - BOTH left and right bilateral grasps (>= 0.05 N on gripper AND jaw pads)
  - At least one physical cross-arm mid-air handover (donor bilateral lift ->
    mid-air bilateral dual-support overlap -> solo receiver bilateral hold)
  - Zero forbidden contacts, actuator/joint limits, wrist camera >= 15 mm
  - Folded-home retreat dwell (>= 1.0 s within 3.0 deg)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.home_poses import home_pose_q_2x6, validate_home_pose_preset
from bimanual_so101.core.task_contract import (
    STRICT_EFFORT_LIMIT_NM,
    STRICT_HOME_TOL_DEG,
    STRICT_SPEED_LIMIT_RAD_S,
    STRICT_WRIST_CAM_CLEARANCE_M,
)

from .task_evaluators import (
    MultiObjectFrame,
    _normalize_limits_2x6x2,
    _pair_force,
    _quat_wxyz_err_deg,
    _quat_wxyz_tilt_deg,
)
from .tasks.multicolor_cube_sort import (
    BIN_NAMES,
    DEFAULT_TARGET_CUBES,
    format_multicolor_sort_prompt,
    same_color_bin_rgb, SAME_COLOR_CONTRACT,
    normalize_color_to_bin,
    parse_multicolor_sort_prompt,
)


def _cube_face_angles_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
    """Return the nearest face-normal angle and the directed local-Z angle."""
    world_z_in_cube = Rotation.from_quat(np.roll(quat_wxyz, -1)).as_matrix()[2]
    face_cosine = float(np.clip(np.max(np.abs(world_z_in_cube)), 0.0, 1.0))
    local_z_cosine = float(np.clip(world_z_in_cube[2], -1.0, 1.0))
    return float(np.degrees(np.arccos(face_cosine))), float(np.degrees(np.arccos(local_z_cosine)))


@dataclass(frozen=True)
class MulticolorCubeSortEvalSpec:
    physics_dt: float = 1.0 / 60.0
    contact_N: float = 0.05
    lift_hold_s: float = 0.30
    handover_dual_hold_s: float = 0.50
    handover_solo_hold_s: float = 0.30
    settle_hold_s: float = 0.50
    retreat_hold_s: float = 1.00
    lift_min_z_m: float = 0.060
    handover_min_z_m: float = 0.120
    pad_half_xy_m: float = 0.050
    sorted_z_min_m: float = 0.022
    sorted_z_max_m: float = 0.032
    cube_max_tilt_deg: float = 15.0
    distractor_max_disp_m: float = 0.015
    distractor_max_ang_deg: float = 20.0
    home_tol_deg: float = STRICT_HOME_TOL_DEG
    effort_limit_Nm: float = STRICT_EFFORT_LIMIT_NM
    speed_limit_rad_s: float = STRICT_SPEED_LIMIT_RAD_S
    wrist_cam_clearance_m: float = STRICT_WRIST_CAM_CLEARANCE_M
    timeout_s: float = 150.0


class MulticolorCubeSortTaskEvaluator:
    """Strict 60 Hz evaluator for ``multicolor_cube_sort_v1``."""

    def __init__(
        self,
        limits: Sequence[Sequence[float]] | np.ndarray,
        adjacent: Any,
        *,
        spec: MulticolorCubeSortEvalSpec = MulticolorCubeSortEvalSpec(),
        home_pose_preset: str = "folded_home_v1",
        supported_relay: bool = False,
    ) -> None:
        self.limits = _normalize_limits_2x6x2(limits)
        self.adjacent = set(adjacent)
        self.spec = spec
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.supported_relay = bool(supported_relay)
        self.reset_state()

    def reset_state(self) -> None:
        self.reset_verified: bool = False
        self.target_cubes: tuple[str, ...] = DEFAULT_TARGET_CUBES
        self.distractors: tuple[str, ...] = ()
        self.bins_xy: dict[str, np.ndarray] = {}
        self.color_to_bin: dict[str, str] = {}
        self.prompt: str = ""
        self.initial_distractor_pos: dict[str, np.ndarray] = {}
        self.initial_distractor_quat: dict[str, np.ndarray] = {}
        self.flags: dict[str, bool] = {
            "left_bilateral_grasp_verified": False,
            "right_bilateral_grasp_verified": False,
            "cross_arm_handover_verified": False,
            "all_cubes_lifted": False,
            "all_cubes_sorted_settled": False,
            "both_arms_home_settled": False,
            "distractors_clean": True,
            "zero_wrong_bin": True,
        }
        if self.supported_relay:
            self.flags["supported_cross_arm_relay_verified"] = False
        self.cube_lifted: dict[str, bool] = {}
        self.cube_lift_dwell: dict[str, float] = {}
        self.cube_ho_state: dict[str, dict[str, Any]] = {}
        self.verified_handovers: list[dict[str, Any]] = []
        self.dwell: dict[str, float] = {"sorted": 0.0, "retreat": 0.0}
        self.max_dwell_s: dict[str, float] = {"sorted": 0.0, "retreat": 0.0}
        self.failure: str | None = None
        self.start_t_s: float = 0.0
        self.last_t_s: float | None = None
        self.elapsed_s: float = 0.0
        self.max_speed: float = 0.0
        self.max_effort: float = 0.0
        self.min_wrist_cam_clearance_m: float = float("inf")
        self.max_tcp_tracking_mm: np.ndarray = np.zeros(2, dtype=np.float64)
        self.collision_violations: int = 0
        self.wrong_bin_violations: int = 0
        self.distractor_contact_violations: int = 0
        self.distractor_max_disp_mm: float = 0.0
        self.distractor_max_ang_deg: float = 0.0
        self.per_cube_final_bin: dict[str, str | None] = {}
        self.last_placement_checks: dict[str, dict[str, Any]] = {}
        self.first_clear_after_handover: dict[str, dict[str, Any]] = {}
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    @property
    def required_objects(self) -> tuple[str, ...]:
        return self.target_cubes + self.distractors

    @property
    def phase(self) -> str:
        if self.flags["both_arms_home_settled"]:
            return "multicolor_sort_home_settled"
        if self.flags["all_cubes_sorted_settled"]:
            return "all_cubes_sorted_settled"
        if self.supported_relay and self.flags["supported_cross_arm_relay_verified"]:
            return "post_supported_relay_sorting"
        if self.flags["cross_arm_handover_verified"]:
            return "post_handover_sorting"
        if self.flags["left_bilateral_grasp_verified"] or self.flags["right_bilateral_grasp_verified"]:
            return "sorting_active"
        return "approach"

    @property
    def success(self) -> bool:
        return bool(self.reset_verified and self.failure is None and (not self.flags["cross_arm_handover_verified"] and all(v for k,v in self.flags.items() if k!="cross_arm_handover_verified") if self.supported_relay else all(self.flags.values())))

    def reset(
        self,
        frame: MultiObjectFrame,
        *,
        color_to_bin: Mapping[str, str],
        bins_xy_usd: Mapping[str, Sequence[float]],
        expected_cubes_xyz: Mapping[str, Sequence[float]],
        expected_distractors_xyz: Mapping[str, Sequence[float]] | None = None,
        expected_quats_wxyz: Mapping[str, Sequence[float]] | None = None,
        prompt: str | None = None,
        bin_colors_rgb: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        """Fail-closed reset verification binding prompt, color_to_bin, bins, cubes, and distractors."""
        try:
            norm_c2b = normalize_color_to_bin(color_to_bin)
            expected_colors=same_color_bin_rgb(norm_c2b)
            if bin_colors_rgb is None or dict(bin_colors_rgb)!=expected_colors:
                raise ValueError("missing/wrong actual same-color platform shader evidence")
            self.bin_colors_rgb=dict(bin_colors_rgb)
            canonical_prompt = format_multicolor_sort_prompt(norm_c2b)
            if prompt is not None:
                parsed = parse_multicolor_sort_prompt(prompt)
                if parsed != norm_c2b or prompt.strip() != canonical_prompt:
                    raise ValueError(
                        f"prompt_assignment_mismatch: prompt={prompt!r} != expected {canonical_prompt!r}"
                    )
            if set(bins_xy_usd.keys()) != set(BIN_NAMES):
                raise ValueError(f"bins_xy_usd must define exact bins {list(BIN_NAMES)}, got {sorted(bins_xy_usd)}")
            bins_clean: dict[str, np.ndarray] = {}
            for bn in BIN_NAMES:
                arr_b = np.asarray(bins_xy_usd[bn], dtype=np.float64)
                if arr_b.shape != (2,) or not np.isfinite(arr_b).all():
                    raise ValueError(f"bins_xy_usd[{bn!r}] must be finite (2,)")
                bins_clean[bn] = arr_b

            target_cubes = tuple(norm_c2b.keys())
            if set(expected_cubes_xyz.keys()) != set(target_cubes):
                raise ValueError(
                    f"expected_cubes_xyz keys {sorted(expected_cubes_xyz)} != target cubes {sorted(target_cubes)}"
                )
            dist_map = dict(expected_distractors_xyz or {})
            distractors = tuple(sorted(str(k) for k in dist_map.keys()))
            if not (2 <= len(distractors) <= 3):
                raise ValueError(f"Expected 2 or 3 distractors, got {len(distractors)}: {distractors}")

            req_objs = target_cubes + distractors
            frame.validate(req_objs, require_measured_kinematics=True)
            if float(frame.t_s) < 0.0:
                raise ValueError("negative_frame_timestamp")
        except ValueError as exc:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"MulticolorCubeSort reset prerequisite failed: {exc}") from exc

        home_err_rad = float(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))
        min_cam_clr_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        max_pad_n = max(float(np.max(frame.object_pad_forces[k])) for k in req_objs)

        max_cube_pos_err = 0.0
        max_cube_ang_err = 0.0
        max_dist_pos_err = 0.0
        max_dist_ang_err = 0.0
        bad_reset_reasons: list[str] = []

        if home_err_rad > np.deg2rad(1.0):
            bad_reset_reasons.append(f"home_err_deg={float(np.degrees(home_err_rad)):.3f}")
        if float(np.max(np.abs(frame.qd))) > 0.025:
            bad_reset_reasons.append("non_zero_joint_vel")
        if max_pad_n >= self.spec.contact_N:
            bad_reset_reasons.append(f"initial_pad_contact={max_pad_n:.4f}N")
        if min_cam_clr_m < self.spec.wrist_cam_clearance_m:
            bad_reset_reasons.append(f"wrist_cam_clearance={min_cam_clr_m:.4f}m")

        for cname in target_cubes:
            st = frame.objects[cname]
            exp_xyz = np.asarray(expected_cubes_xyz[cname], dtype=np.float64)
            if exp_xyz.shape == (2,):
                exp_xyz = np.r_[exp_xyz, 0.020]
            pos_err = float(np.linalg.norm(st[:3] - exp_xyz))
            max_cube_pos_err = max(max_cube_pos_err, pos_err)
            exp_q = (
                np.asarray(expected_quats_wxyz[cname], dtype=np.float64)
                if expected_quats_wxyz and cname in expected_quats_wxyz
                else None
            )
            ang_err = _quat_wxyz_err_deg(st[3:7], exp_q) if exp_q is not None else _quat_wxyz_tilt_deg(st[3:7])
            max_cube_ang_err = max(max_cube_ang_err, ang_err)
            tbl_n = _pair_force(frame.pair_forces, cname, "Table")
            if pos_err > 0.002 or ang_err > 1.0:
                bad_reset_reasons.append(f"{cname}:pose_err({pos_err*1000:.2f}mm,{ang_err:.2f}deg)")
            if float(np.linalg.norm(st[7:10])) > 0.025 or float(np.linalg.norm(st[10:13])) > 0.1:
                bad_reset_reasons.append(f"{cname}:not_at_rest")
            if not (0.30 < tbl_n < 0.70):
                bad_reset_reasons.append(f"{cname}:table_force={tbl_n:.3f}N")
            for bn in BIN_NAMES:
                if _pair_force(frame.pair_forces, cname, bn) >= self.spec.contact_N:
                    bad_reset_reasons.append(f"{cname}:initial_bin_contact:{bn}")

        init_dist_pos: dict[str, np.ndarray] = {}
        init_dist_quat: dict[str, np.ndarray] = {}
        for dname in distractors:
            st = frame.objects[dname]
            exp_xyz = np.asarray(dist_map[dname], dtype=np.float64)
            pos_err = float(np.linalg.norm(st[:3] - exp_xyz))
            max_dist_pos_err = max(max_dist_pos_err, pos_err)
            exp_q = (
                np.asarray(expected_quats_wxyz[dname], dtype=np.float64)
                if expected_quats_wxyz and dname in expected_quats_wxyz
                else None
            )
            ang_err = _quat_wxyz_err_deg(st[3:7], exp_q) if exp_q is not None else _quat_wxyz_tilt_deg(st[3:7])
            max_dist_ang_err = max(max_dist_ang_err, ang_err)
            tbl_n = _pair_force(frame.pair_forces, dname, "Table")
            if pos_err > 0.002 or ang_err > 1.0:
                bad_reset_reasons.append(f"{dname}:pose_err({pos_err*1000:.2f}mm,{ang_err:.2f}deg)")
            if float(np.linalg.norm(st[7:10])) > 0.025 or float(np.linalg.norm(st[10:13])) > 0.1:
                bad_reset_reasons.append(f"{dname}:not_at_rest")
            if not (0.20 < tbl_n < 1.50):
                bad_reset_reasons.append(f"{dname}:table_force={tbl_n:.3f}N")
            init_dist_pos[dname] = st[:3].copy()
            init_dist_quat[dname] = st[3:7].copy()

        # Zero initial object-object contact.
        for i, oa in enumerate(req_objs):
            for ob in req_objs[i + 1 :]:
                if _pair_force(frame.pair_forces, oa, ob) >= self.spec.contact_N:
                    bad_reset_reasons.append(f"initial_obj_contact:{oa}:{ob}")

        metrics = {
            "max_cube_pos_err_mm": max_cube_pos_err * 1000.0,
            "max_cube_ang_err_deg": max_cube_ang_err,
            "max_distractor_pos_err_mm": max_dist_pos_err * 1000.0,
            "max_distractor_ang_err_deg": max_dist_ang_err,
            "home_err_deg": float(np.degrees(home_err_rad)),
            "max_pad_n": max_pad_n,
            "min_wrist_cam_clearance_m": min_cam_clr_m,
            "reasons": bad_reset_reasons,
        }
        if bad_reset_reasons:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"MulticolorCubeSort reset check failed: {metrics}")

        self.reset_state()
        self.target_cubes = target_cubes
        self.distractors = distractors
        self.bins_xy = bins_clean
        self.color_to_bin = dict(norm_c2b)
        self.prompt = canonical_prompt
        self.initial_distractor_pos = init_dist_pos
        self.initial_distractor_quat = init_dist_quat
        self.cube_lifted = {c: False for c in target_cubes}
        self.cube_lift_dwell = {c: 0.0 for c in target_cubes}
        self.cube_ho_state = {
            c: {
                "donor_arm": None,
                "donor_lifted": False,
                "dual_dwell_s": 0.0,
                "dual_verified": False,
                "solo_dwell_s": 0.0,
                "handover_verified": False,
                "direction": None,
            }
            for c in target_cubes
        }
        self.per_cube_final_bin = {c: None for c in target_cubes}
        self.reset_metrics = metrics
        self.start_t_s = float(frame.t_s)
        self.last_t_s = float(frame.t_s)
        self.min_wrist_cam_clearance_m = min_cam_clr_m
        self.reset_verified = True

    def update(self, frame: MultiObjectFrame) -> None:
        if self.failure is not None:
            return
        if not self.reset_verified or self.last_t_s is None:
            self._fail("reset_required")
            return
        try:
            frame.validate(self.required_objects, require_measured_kinematics=True)
        except ValueError as exc:
            self._fail(str(exc))
            return

        # 1. Strictly monotonic 60 Hz timestamp check.
        obs_dt = float(frame.t_s) - float(self.last_t_s)
        if obs_dt <= 0.0 or abs(obs_dt - self.spec.physics_dt) > 1e-3:
            self._fail("invalid_frame_timestamp")
            return
        dt = obs_dt
        self.last_t_s = float(frame.t_s)
        self.elapsed_s = float(frame.t_s) - float(self.start_t_s)

        # 2. Wrist-camera clearance, actuator torque/speed, and joint-limit guards.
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

        target_set = frozenset(self.target_cubes)
        dist_set = frozenset(self.distractors)
        bin_set = frozenset(BIN_NAMES)

        # 3. Distractor contact & displacement guards (zero tolerance on contact >= 0.05 N or > 15 mm / > 20 deg).
        for dname in self.distractors:
            d_st = frame.objects[dname]
            if float(d_st[2]) < -0.02:
                self.flags["distractors_clean"] = False
                self._fail(f"distractor_fell_off_table:{dname}")
                return
            disp_m = float(np.linalg.norm(d_st[:3] - self.initial_distractor_pos[dname]))
            ang_deg = _quat_wxyz_err_deg(d_st[3:7], self.initial_distractor_quat[dname])
            self.distractor_max_disp_mm = max(self.distractor_max_disp_mm, disp_m * 1000.0)
            self.distractor_max_ang_deg = max(self.distractor_max_ang_deg, ang_deg)
            if disp_m > self.spec.distractor_max_disp_m or ang_deg > self.spec.distractor_max_ang_deg:
                self.flags["distractors_clean"] = False
                self._fail(f"distractor_displaced:{dname}")
                return
            if float(np.max(frame.object_pad_forces[dname])) >= self.spec.contact_N:
                self.distractor_contact_violations += 1
                self.collision_violations += 1
                self.flags["distractors_clean"] = False
                self._fail(f"distractor_contact:{dname}:robot_pad")
                return
            for other in self.required_objects + BIN_NAMES:
                if other == dname:
                    continue
                if _pair_force(frame.pair_forces, dname, other) >= self.spec.contact_N:
                    self.distractor_contact_violations += 1
                    self.collision_violations += 1
                    self.flags["distractors_clean"] = False
                    self._fail(f"distractor_contact:{dname}:{other}")
                    return

        # 4. Wrong-bin contact and cube-cube contact audit via pair_forces.
        for i, ca in enumerate(self.target_cubes):
            assigned_bin = self.color_to_bin[ca]
            for bn in BIN_NAMES:
                if bn != assigned_bin and _pair_force(frame.pair_forces, ca, bn) >= self.spec.contact_N:
                    self.wrong_bin_violations += 1
                    self.collision_violations += 1
                    self.flags["zero_wrong_bin"] = False
                    self._fail(f"wrong_bin_placement:{ca}:{bn}")
                    return
            for cb in self.target_cubes[i + 1 :]:
                if _pair_force(frame.pair_forces, ca, cb) >= self.spec.contact_N:
                    self.collision_violations += 1
                    self._fail(f"forbidden_contact:{ca}:{cb}")
                    return

        # 5. Full contact list audit (robot links, distractors, wrong bins, cube-cube).
        for src, dst, force in frame.contacts:
            if force < self.spec.contact_N or src == dst:
                continue
            if src in dist_set or dst in dist_set:
                other = dst if src in dist_set else src
                dname = src if src in dist_set else dst
                if other != "Table":
                    self.distractor_contact_violations += 1
                    self.collision_violations += 1
                    self.flags["distractors_clean"] = False
                    self._fail(f"distractor_contact:{dname}:{other}")
                    return
                continue
            if "/" not in src and "/" not in dst:
                # Non-robot pair: allow only target_cube:Table and target_cube:assigned_bin.
                if src in target_set and dst in bin_set:
                    if dst != self.color_to_bin[src]:
                        self.wrong_bin_violations += 1
                        self.collision_violations += 1
                        self.flags["zero_wrong_bin"] = False
                        self._fail(f"wrong_bin_placement:{src}:{dst}")
                        return
                elif dst in target_set and src in bin_set:
                    if src != self.color_to_bin[dst]:
                        self.wrong_bin_violations += 1
                        self.collision_violations += 1
                        self.flags["zero_wrong_bin"] = False
                        self._fail(f"wrong_bin_placement:{dst}:{src}")
                        return
                elif src in target_set and dst in target_set:
                    self.collision_violations += 1
                    self._fail(f"forbidden_contact:{src}:{dst}")
                    return
                continue
            if "/" not in src and "/" in dst:
                src, dst = dst, src
            side, body = src.split("/", 1)
            allowed = dst == "Table" and body == "base"
            if "/" in dst:
                other_side, other_body = dst.split("/", 1)
                allowed |= side == other_side and frozenset((body, other_body)) in self.adjacent
            if dst in target_set and body in ("gripper", "jaw"):
                allowed = True
            if not allowed:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{src}:{dst}")
                return

        # 6. Per-cube lift, bilateral grasp, cross-arm handover, and target-bin settlement checks.
        all_cubes_sorted_now = True
        for cname in self.target_cubes:
            st = frame.objects[cname]
            if float(st[2]) < -0.02:
                self._fail(f"object_fell_off_table:{cname}")
                return
            pads = frame.object_pad_forces[cname]
            l_supp = float(np.min(pads[0])) >= self.spec.contact_N
            r_supp = float(np.min(pads[1])) >= self.spec.contact_N
            l_any = float(np.max(pads[0])) >= self.spec.contact_N
            r_any = float(np.max(pads[1])) >= self.spec.contact_N
            no_pads = float(np.max(pads)) < self.spec.contact_N

            if l_supp:
                self.flags["left_bilateral_grasp_verified"] = True
            if r_supp:
                self.flags["right_bilateral_grasp_verified"] = True

            # Lift milestone per cube.
            lifted_now = float(st[2]) >= self.spec.lift_min_z_m and (l_supp or r_supp)
            self.cube_lift_dwell[cname] = self.cube_lift_dwell[cname] + dt if lifted_now else 0.0
            if self.cube_lift_dwell[cname] + 1e-9 >= self.spec.lift_hold_s:
                self.cube_lifted[cname] = True

            # Cross-arm mid-air handover state machine for this cube.
            ho = self.cube_ho_state[cname]
            tbl_n = _pair_force(frame.pair_forces, cname, "Table")
            max_bin_n = max(_pair_force(frame.pair_forces, cname, bn) for bn in BIN_NAMES)
            in_air_free = float(st[2]) >= self.spec.handover_min_z_m and tbl_n < self.spec.contact_N and max_bin_n < self.spec.contact_N

            if not ho["handover_verified"]:
                if not ho["dual_verified"]:
                    if ho["donor_arm"] is None:
                        if float(st[2]) >= self.spec.lift_min_z_m and l_supp and not r_any:
                            ho["donor_arm"] = "left"
                            ho["donor_lifted"] = True
                        elif float(st[2]) >= self.spec.lift_min_z_m and r_supp and not l_any:
                            ho["donor_arm"] = "right"
                            ho["donor_lifted"] = True
                    else:
                        if in_air_free and l_supp and r_supp:
                            ho["dual_dwell_s"] += dt
                            if ho["dual_dwell_s"] + 1e-9 >= self.spec.handover_dual_hold_s:
                                ho["dual_verified"] = True
                                ho["direction"] = "L->R" if ho["donor_arm"] == "left" else "R->L"
                        else:
                            ho["dual_dwell_s"] = 0.0
                else:
                    receiver_is_right = ho["donor_arm"] == "left"
                    solo_recv = (
                        in_air_free
                        and (r_supp and not l_any if receiver_is_right else l_supp and not r_any)
                    )
                    if solo_recv:
                        ho["solo_dwell_s"] += dt
                        if ho["solo_dwell_s"] + 1e-9 >= self.spec.handover_solo_hold_s:
                            ho["handover_verified"] = True
                            self.flags["cross_arm_handover_verified"] = True
                            self.verified_handovers.append(
                                {
                                    "cube": cname,
                                    "direction": ho["direction"],
                                    "donor_arm": ho["donor_arm"],
                                    "receiver_arm": "right" if receiver_is_right else "left",
                                    "t_s": float(frame.t_s),
                                    "dual_dwell_s": round(float(ho["dual_dwell_s"]), 4),
                                    "solo_dwell_s": round(float(ho["solo_dwell_s"]), 4),
                                }
                            )
                    elif not (l_supp and r_supp):
                        ho["solo_dwell_s"] = 0.0

            # Check geometric wrong-bin resting even if pair_forces missed it.
            assigned_bin = self.color_to_bin[cname]
            vel_rest = float(np.linalg.norm(st[7:10])) < 0.015 and float(np.linalg.norm(st[10:13])) < 0.15
            for bn, bxy in self.bins_xy.items():
                in_b_xy = bool(np.all(np.abs(st[:2] - bxy) <= self.spec.pad_half_xy_m))
                if bn != assigned_bin and no_pads and in_b_xy and self.spec.sorted_z_min_m <= float(st[2]) <= self.spec.sorted_z_max_m and vel_rest:
                    self.wrong_bin_violations += 1
                    self.flags["zero_wrong_bin"] = False
                    self._fail(f"wrong_bin_placement:{cname}:{bn}")
                    return

            assigned_xy = self.bins_xy[assigned_bin]
            on_assigned_n = _pair_force(frame.pair_forces, cname, assigned_bin)
            xy_error = st[:2] - assigned_xy
            face_deg, tilt_deg = _cube_face_angles_deg(st[3:7])
            checks = {
                "lifted": self.cube_lifted[cname],
                "pads_clear": no_pads,
                "inside_xy": bool(np.all(np.abs(xy_error) <= self.spec.pad_half_xy_m)),
                "inside_z": self.spec.sorted_z_min_m <= float(st[2]) <= self.spec.sorted_z_max_m,
                "face_alignment": face_deg <= self.spec.cube_max_tilt_deg,
                "bin_support": 0.30 <= on_assigned_n <= 0.75,
                "table_clear": tbl_n < self.spec.contact_N,
                "at_rest": vel_rest,
            }
            in_assigned = all(checks.values())
            placement = {
                "t_s": float(frame.t_s),
                "assigned_bin": assigned_bin,
                "xyz_m": st[:3].tolist(),
                "xy_error_m": xy_error.tolist(),
                "linear_speed_m_s": float(np.linalg.norm(st[7:10])),
                "angular_speed_rad_s": float(np.linalg.norm(st[10:13])),
                "tilt_deg": tilt_deg,
                "nearest_face_tilt_deg": face_deg,
                "pad_forces_n": pads.tolist(),
                "bin_n": on_assigned_n,
                "table_n": tbl_n,
                "failed_checks": [key for key, passed in checks.items() if not passed],
            }
            self.last_placement_checks[cname] = placement
            if ho["handover_verified"] and no_pads and cname not in self.first_clear_after_handover:
                self.first_clear_after_handover[cname] = placement
            self.per_cube_final_bin[cname] = assigned_bin if in_assigned else None
            if not in_assigned:
                all_cubes_sorted_now = False

        if all(self.cube_lifted.values()):
            self.flags["all_cubes_lifted"] = True

        sorted_gate_now = (
            all_cubes_sorted_now
            and self.flags["all_cubes_lifted"]
            and self.flags["left_bilateral_grasp_verified"]
            and self.flags["right_bilateral_grasp_verified"]
            and self.flags["supported_cross_arm_relay_verified" if self.supported_relay else "cross_arm_handover_verified"]
        )
        self.dwell["sorted"] = self.dwell["sorted"] + dt if sorted_gate_now else 0.0
        self.max_dwell_s["sorted"] = max(self.max_dwell_s["sorted"], self.dwell["sorted"])
        if self.dwell["sorted"] + 1e-9 >= self.spec.settle_hold_s:
            self.flags["all_cubes_sorted_settled"] = True

        arms_home = float(np.degrees(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))) < self.spec.home_tol_deg
        retreat_now = self.flags["all_cubes_sorted_settled"] and sorted_gate_now and arms_home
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
            "prompt": self.prompt,
            "color_to_bin": dict(self.color_to_bin),
            "color_match_contract": SAME_COLOR_CONTRACT,
            "bin_colors_rgb": getattr(self,"bin_colors_rgb",{}),
            "native_shader_color_proof": getattr(self,"native_shader_color_proof",{}),
            "bins_xy_usd": {k: [float(v[0]), float(v[1])] for k, v in self.bins_xy.items()},
            "target_cubes": list(self.target_cubes),
            "distractors": list(self.distractors),
            "left_bilateral_grasp_verified": bool(self.flags["left_bilateral_grasp_verified"]),
            "right_bilateral_grasp_verified": bool(self.flags["right_bilateral_grasp_verified"]),
            "cross_arm_handover_verified": bool(self.flags["cross_arm_handover_verified"]),
            "cross_arm_handover_count": len(self.verified_handovers),
            **({"supported_cross_arm_relay_verified": bool(self.flags["supported_cross_arm_relay_verified"]), "route_contract": "supported_table_relay_dynamic_retention_edge_v8"} if self.supported_relay else {}),
            "verified_handovers": list(self.verified_handovers),
            "per_cube_lifted": {k: bool(v) for k, v in self.cube_lifted.items()},
            "per_cube_final_bin": dict(self.per_cube_final_bin),
            "last_placement_checks": dict(self.last_placement_checks),
            "first_clear_after_handover": dict(self.first_clear_after_handover),
            "max_sorted_dwell_s": float(self.max_dwell_s["sorted"]),
            "max_retreat_dwell_s": float(self.max_dwell_s["retreat"]),
            "distractor_max_disp_mm": round(float(self.distractor_max_disp_mm), 3),
            "distractor_max_ang_deg": round(float(self.distractor_max_ang_deg), 3),
            "distractor_contact_violations": int(self.distractor_contact_violations),
            "wrong_bin_violations": int(self.wrong_bin_violations),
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


__all__ = [
    "MulticolorCubeSortEvalSpec",
    "MulticolorCubeSortTaskEvaluator",
]
