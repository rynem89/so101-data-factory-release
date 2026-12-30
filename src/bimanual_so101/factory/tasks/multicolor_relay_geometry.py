"""Internal CPU geometry for explicit supported-relay route within same-color sorting."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.task_contract import STRICT_WRIST_CAM_CLEARANCE_M
from bimanual_so101.factory.contracts import canonical_so101_embodiment
from bimanual_so101.factory.task_evaluators import MultiObjectFrame, _pair_force
from bimanual_so101.factory.tasks.cooperative_stack_cpu import arm_plan, verts
from bimanual_so101.factory.tasks.cube_stack import audit_pickup_approach_fixed_finger
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import usd_xy_to_sg_xy
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    camera_to_cube_clearance,
    forward_kinematics,
    gripper_table_clearance,
    inter_arm_clearance,
    use_arm_layout,
)

SEED = 990983
STATION = (0.0, -0.27)
PAD = (-0.18, -0.05)
PAD_HALF_WIDTH_M = 0.06
CUBE = "GreenCube"
PAD_NAME = "BinLeft"
CONTACT_N = 0.05
PHYSICS_HZ = 60
EMBODIMENT = canonical_so101_embodiment()
HOME = np.array([EMBODIMENT.q_home_left_rad, EMBODIMENT.q_home_right_rad])


def settled_station_pose(frames: Sequence[MultiObjectFrame]) -> tuple[tuple[float, float], float]:
    """Prepare a receiver source pose from the trusted native boundary trace.

    Only evaluates the boundary. The live owner must independently enforce its
    usual guards and bind the frames to the same episode and completed donor.
    """
    if len(frames) != 31:
        raise ValueError("station requires 31 measured samples spanning 0.50 s")
    times = np.array([frame.t_s for frame in frames])
    if not np.allclose(np.diff(times), 1 / PHYSICS_HZ, atol=1e-6, rtol=0):
        raise ValueError("missing or unordered station substeps")

    states = []
    for frame in frames:
        frame.validate((CUBE,), require_measured_kinematics=True)
        state = np.asarray(frame.objects[CUBE])
        rot = Rotation.from_quat(np.roll(state[3:7], -1)).as_matrix()
        table_support_n = _pair_force(frame.pair_forces, CUBE, "Table")
        if (
            np.max(np.abs(frame.q - HOME)) > np.deg2rad(1)
            or np.max(np.abs(frame.qd)) > 0.025
            or np.min(frame.wrist_cam_clearance_m) < STRICT_WRIST_CAM_CLEARANCE_M
            or np.linalg.norm(state[:2] - STATION) > 0.004
            or abs(state[2] - 0.020) > 0.002
            or np.linalg.norm(state[7:10]) > 0.025
            or np.linalg.norm(state[10:13]) > 0.10
            or rot[2, 2] < np.cos(np.deg2rad(2))
            or np.any(frame.object_pad_forces[CUBE] >= CONTACT_N)
            or not 0.30 < table_support_n < 0.70
            or any(_pair_force(frame.pair_forces, CUBE, bn) >= CONTACT_N for bn in ("BinLeft", "BinCenter", "BinRight"))
        ):
            raise ValueError("cube is not released and settled on the table with both arms at home")
        states.append(state)
    xyz = np.array([state[:3] for state in states])
    if np.linalg.norm(xyz - xyz[-1], axis=1).max() > 0.001:
        raise ValueError("station cube drift exceeds 1 mm over the measured dwell")

    state = states[-1]
    # The existing tabletop pickup assumes a 20 mm center. Its permitted
    # station-height variation is checked above. Convert measured WXYZ to yaw.
    rotation = Rotation.from_quat(np.roll(state[3:7], -1)).as_matrix()
    return tuple(float(value) for value in state[:2]), float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def _plan_leg(arm: str, source: tuple[float, float], yaw: float):
    donor = arm == "right"
    goal = STATION if donor else PAD
    z_goal = 0.020 if donor else 0.026
    with use_arm_layout(EMBODIMENT.arm_layout_preset):
        path, events, tcp_to_cube, release, report = arm_plan(
            arm, source, goal, yaw, z_goal, EMBODIMENT, SEED if donor else SEED + 100,
        )
        index = 1 if donor else 0
        held = HOME[1 - index]
        tape = np.tile(HOME.reshape(1, 12), (len(path), 1)).astype("<f4")
        tape[:, index * 6:(index + 1) * 6] = path
        home = HOME.reshape(12).astype("<f4")
        if not np.array_equal(tape[0], home) or not np.all(tape[-60:] == home):
            raise ValueError(f"{arm} leg has incorrect home endpoints/dwell")
        bounds = validate_raw_recovery_action_bounds(tape)
        delta = np.abs(np.diff(tape, axis=0))
        pickup = audit_pickup_approach_fixed_finger(
            path[:, :5], arm, source, np.degrees(yaw - np.pi / 2),
            pre_pick_tick=events["pre_pick"], grasp_locked_tick=events["grasp_locked"],
        )
        frozen_fk = forward_kinematics(held[:5], "left" if donor else "right")
        clearance = {"inter_arm_m": np.inf, "gripper_table_m": np.inf, "camera_table_m": np.inf,
                     "held_cube_bottom_m": np.inf, "camera_cube_m": np.inf}
        goal_sg = np.array(usd_xy_to_sg_xy(*goal))
        for tick, q_path in enumerate(tape):
            q = q_path[index * 6:(index + 1) * 6]
            fk = forward_kinematics(q[:5], arm)
            left, right = (frozen_fk, fk) if donor else (fk, frozen_fk)
            carrying = events["grasp_locked"] <= tick <= events["released"]
            min_gap = inter_arm_clearance(
                left, right, left_carrying=carrying and not donor, right_carrying=carrying and donor,
                left_gripper_q=float(q_path[5]), right_gripper_q=float(q_path[11]),
            )
            clearance["inter_arm_m"] = min(clearance["inter_arm_m"], min_gap)
            clearance["gripper_table_m"] = min(clearance["gripper_table_m"], gripper_table_clearance(fk, q[5]),
                                               gripper_table_clearance(frozen_fk, held[5]))
            clearance["camera_table_m"] = min(clearance["camera_table_m"], camera_table_clearance(fk),
                                               camera_table_clearance(frozen_fk))
            if carrying:
                cube = fk.T_tcp @ tcp_to_cube
                cube_vertices = verts(cube)
                clearance["held_cube_bottom_m"] = min(clearance["held_cube_bottom_m"], float(cube_vertices[:, 2].min()))
                clearance["camera_cube_m"] = min(clearance["camera_cube_m"], camera_to_cube_clearance(fk, cube),
                                                   camera_to_cube_clearance(frozen_fk, cube))
                if tick < events["placement_pose"]:
                    # AABB overlap is conservative near the edges of the pad.
                    pad_origin = np.array(usd_xy_to_sg_xy(*PAD))
                    overlaps = np.all(cube_vertices[:, :2].max(axis=0) >= pad_origin - PAD_HALF_WIDTH_M)
                    overlaps &= np.all(cube_vertices[:, :2].min(axis=0) <= pad_origin + PAD_HALF_WIDTH_M)
                    if overlaps and cube_vertices[:, 2].min() < 0.005:
                        raise ValueError(f"{arm} pre-release payload intersects the pad")
        corners = verts(release)
        z_support = 0.0 if donor else 0.006
        checks = {
            "absolute_bounds": bool(bounds["valid"]),
            "arm_rate": float(delta[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].max()) <= 0.035 + 1e-6,
            "jaw_rate": float(delta[:, [5, 11]].max()) <= 0.04 + 1e-6,
            "fixed_finger_pickup": bool(pickup["min_full_approach_margin_mm"] >= 1.0),
            "camera_pickup": bool(pickup["min_camera_cube_clr_mm"] >= 12.5),
            "inter_arm_no_cograsp": bool(clearance["inter_arm_m"] >= 0.025),
            "gripper_table": bool(clearance["gripper_table_m"] >= 0.0091),
            "camera_table": bool(clearance["camera_table_m"] >= 0.015),
            "camera_held_cube": bool(clearance["camera_cube_m"] >= 0.0125),
            "nominal_payload_table": bool(clearance["held_cube_bottom_m"] >= -0.001),
            "release_center": bool(report["release_xy_error_mm"] <= 1 and report["release_tilt_deg"] <= 2),
            "release_bottom": bool(abs(float(corners[:, 2].min()) - z_support) <= 0.001),
            "release_inside_pad": bool(donor or np.max(np.abs(corners[:, :2] - goal_sg)) < 0.05),
        }
        if not all(checks.values()):
            raise ValueError(f"{arm} leg CPU HOLD: {checks}")
    return tape, {
        "arm": arm, "events": events, "clearance": {k: float(v) for k, v in clearance.items()},
        "checks": checks, "pickup": pickup, "release": report, "tcp_to_cube": tcp_to_cube.tolist(),
        "ticks": len(tape), "command_bytes_sha256": hashlib.sha256(tape.tobytes()).hexdigest(),
    }, release
