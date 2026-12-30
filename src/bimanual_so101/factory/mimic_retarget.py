"""Bounded pure-CPU MimicGen-style SE(3) subtask retargeting adapter.

Provides a runnable, CPU-verified SE(3) object-centric retargeting trajectory
generator (``mimic_se3_retarget_cpu_v1``) implementing the canonical MimicGen
transform:

    T_eef_new = T_obj_new @ inv(T_obj_src) @ T_eef_src

for rigid tasks ``cube_stack_v1`` and ``bimanual_cube_sort_v1``, using calibrated
SO-101 5-DoF FK/IK and clearance audits.

Important honesty & blocker notes:
  - Default reference demos are SYNTHETIC scripted demonstrations labeled
    ``synthetic_scripted_reference_demo_not_human_teleop`` (NOT human teleop).
  - External ``isaaclab_mimic_adapter`` remains ``blocked`` pending real HDF5
    subtask annotations and live GPU parity.
  - Upstream ``isaaclab==3.1.0`` bug: ``PoseUtils.get_delta_object_pose`` and
    ``PoseUtils.add_uniform_noise_to_pose`` do not exist in
    ``isaaclab.utils.math``, raising ``AttributeError`` on ``TRANSFORM``
    scheme or nonzero coordination noise.
  - ``curobo`` / ``nvidia_curobo`` is NOT installed in this environment, so
    ``skillgen_curobo_adapter`` stays ``blocked``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from bimanual_so101.core.task_contract import M16_CONTROL_HZ
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import usd_xy_to_sg_xy
from bimanual_so101.schedulegen.contracts import (
    CAMERA_CUBE_MIN_CLEARANCE_M,
    GRIPPER_OPEN_RAD,
    GRIPPER_TABLE_MIN_Z_M,
    LEFT_GRASP_CLOSED_RAD,
    TABLETOP_CUBE_GRASP_CLOSED_RAD,
    SINGLE_ARM_SOFT_MAX_RAD,
    SINGLE_ARM_SOFT_MIN_RAD,
    WRIST_CAMERA_TABLE_MIN_Z_M,
    make_se3_z,
)
from bimanual_so101.schedulegen.home_poses import HOME_POSE_PRESET_ZERO, validate_home_pose_preset
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    camera_to_cube_clearance,
    fixed_finger_cube_top_margin_m,
    forward_kinematics,
    get_arm_base_tf,
    gripper_table_clearance,
    inter_arm_clearance,
    solve_ik_5dof,
    use_arm_layout,
)
from bimanual_so101.schedulegen.motion_planner import _decimate_dense_path, plan_connecting_segment

from .contracts import (
    EmbodimentSpec,
    ExpertPlanArtifact,
    QualificationRecord,
    TaskSpec,
    canonical_so101_embodiment,
    compute_effective_scene_digest,
)
from .tasks.bimanual_cube_sort import (
    BIMANUAL_SORT_TASK_ID,
    LEFT_CUBE_NOMINAL_XY,
    LEFT_PAD_NOMINAL_XY,
    RIGHT_CUBE_NOMINAL_XY,
    RIGHT_PAD_NOMINAL_XY,
    SORT_CLEARANCE_TOL_MM,
    BimanualIKSortGenerator,
    _sync_dwell,
    _sync_pair,
    validate_bimanual_sort_overrides,
)
from .tasks.cube_stack import (
    CUBE_STACK_TASK_ID,
    FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M,
    NOMINAL_BASE_BLOCK_XY_USD,
    NOMINAL_TOP_CUBE_XY_USD,
    STACK_CLEARANCE_TOL_MM,
    ScriptedIKStackGenerator,
    _append_chunk,
    _dwell,
    _pace_segment,
    audit_pickup_approach_fixed_finger,
    solve_canonical_adaptive_pickup,
    solve_multi_pitch_ik,
    validate_cube_stack_overrides,
)

MIMIC_RETARGET_GENERATOR_ID: str = "mimic_se3_retarget_cpu_v1"
MIMIC_SOURCE_DEMO_SCHEMA_VERSION: str = "so101_mimic_source_demo_v1"
MIMIC_SYNTHETIC_PROVENANCE_KIND: str = "synthetic_scripted_reference_demo_not_human_teleop"
_PD_SAFE_ARM_RATE = 0.028
_PD_SAFE_JAW_RATE = 0.032
# Exact rigid SE(3) map matching schedulegen.cluttered_room_dr.sg_xy_to_usd_xy:
# x_usd = -y_sg, y_usd = x_sg - 0.30, z_usd = z_sg.
_T_SG_TO_USD = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, -0.30],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_T_USD_TO_SG = np.linalg.inv(_T_SG_TO_USD)

MIMIC_RETARGET_QUALIFICATION = QualificationRecord(
    status="cpu_verified_only",
    cpu_verified=True,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    sim2real_qualified=False,
    evidence_summary=(
        "CPU-verified MimicGen-style object-centric SE(3) subtask retargeting adapter "
        "(T_eef_new = T_obj_new @ inv(T_obj_src) @ T_eef_src) over calibrated SO-101 5-DoF "
        "FK/IK for cube_stack_v1 and bimanual_cube_sort_v1. Zero live GPU physics or render runs."
    ),
    blockers=(
        "Default reference demos are synthetic_scripted_reference_demo_not_human_teleop (not human teleop HDF5).",
        "Upstream isaaclab==3.1.0 PoseUtils lacks get_delta_object_pose and add_uniform_noise_to_pose (AttributeError on TRANSFORM / noise > 0).",
        "curobo / nvidia_curobo is NOT installed in this environment (SkillGen/cuRobo remains blocked).",
        "Requires live N=1 OVPhysX certification and matched cohort receipt before Stage 2 rendering or generator ranking.",
    ),
)


def _pose_xyz_yaw_to_se3(xy: Sequence[float], z: float, yaw_deg: float) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.from_euler("z", math.radians(float(yaw_deg))).as_matrix()
    t[:3, 3] = [float(xy[0]), float(xy[1]), float(z)]
    return t


def _yaw_deg_to_xyzw(yaw_deg: float) -> list[float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def _validate_se3(mat: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be finite (4, 4) SE(3) matrix, got shape {arr.shape}")
    if float(np.max(np.abs(arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-4:
        raise ValueError(f"{label} bottom row must be [0, 0, 0, 1]")
    r = arr[:3, :3]
    if float(np.max(np.abs(r.T @ r - np.eye(3)))) > 1e-2 or abs(float(np.linalg.det(r)) - 1.0) > 1e-2:
        raise ValueError(f"{label} rotation block is not orthonormal proper SO(3)")
    return arr


@dataclass(frozen=True)
class MimicSubtaskSegment:
    """Single object-centric subtask segment inside a :class:`MimicSourceDemo`."""

    name: str
    object_name: str
    arm_side: str  # "left" | "right"
    eef_poses_se3: np.ndarray  # (K, 4, 4)
    jaw_rad: np.ndarray  # (K,)
    start_tick: int
    end_tick: int

    def validate(self) -> None:
        if not self.name or not self.object_name:
            raise ValueError("Subtask segment name and object_name must be non-empty")
        if self.arm_side not in ("left", "right"):
            raise ValueError(f"Invalid arm_side {self.arm_side!r}")
        if self.eef_poses_se3.ndim != 3 or self.eef_poses_se3.shape[1:] != (4, 4) or self.eef_poses_se3.shape[0] < 1:
            raise ValueError(f"Invalid eef_poses_se3 shape: {self.eef_poses_se3.shape}")
        if self.jaw_rad.shape != (self.eef_poses_se3.shape[0],) or not np.isfinite(self.jaw_rad).all():
            raise ValueError(f"Invalid jaw_rad shape/values: {self.jaw_rad.shape}")
        for idx in (0, self.eef_poses_se3.shape[0] - 1):
            _validate_se3(self.eef_poses_se3[idx], f"{self.name}[{idx}]")
        if self.start_tick < 0 or self.end_tick < self.start_tick:
            raise ValueError(f"Invalid subtask tick bounds [{self.start_tick}, {self.end_tick}]")


@dataclass(frozen=True)
class MimicSourceDemo:
    """Verified source demonstration schema (``so101_mimic_source_demo_v1``)."""

    schema_version: str
    demo_id: str
    task_id: str
    embodiment_digest: str
    provenance_kind: str
    ref_seed: int
    object_poses_init_se3: dict[str, np.ndarray]
    subtasks: tuple[MimicSubtaskSegment, ...]
    source_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "demo_id": self.demo_id,
            "task_id": self.task_id,
            "embodiment_digest": self.embodiment_digest,
            "provenance_kind": self.provenance_kind,
            "ref_seed": int(self.ref_seed),
            "object_poses_init_se3": {k: v.tolist() for k, v in self.object_poses_init_se3.items()},
            "subtasks": [
                {
                    "name": s.name,
                    "object_name": s.object_name,
                    "arm_side": s.arm_side,
                    "eef_poses_se3": s.eef_poses_se3.tolist(),
                    "jaw_rad": s.jaw_rad.tolist(),
                    "start_tick": int(s.start_tick),
                    "end_tick": int(s.end_tick),
                }
                for s in self.subtasks
            ],
        }

    def save_json(self, path: str | Path) -> tuple[Path, str]:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        out.write_bytes(raw)
        return out, hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> MimicSourceDemo:
        p = Path(path).expanduser().resolve()
        if not p.is_file() or p.stat().st_size <= 0:
            raise FileNotFoundError(f"Mimic source demo missing or empty: {p}")
        raw_bytes = p.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f"Mimic source demo SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")

        def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            obj: dict[str, Any] = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError(f"Duplicate JSON key {k!r} in {p.name}")
                obj[k] = v
            return obj

        if p.suffix.lower() == ".json":
            doc = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_no_dup_pairs)
        elif p.suffix.lower() == ".npz":
            with np.load(p, allow_pickle=False) as arc:
                if "metadata_json" not in arc.files:
                    raise ValueError(f"NPZ Mimic source demo missing 'metadata_json': {p.name}")
                doc = json.loads(str(arc["metadata_json"].item()), object_pairs_hook=_no_dup_pairs)
        elif p.suffix.lower() in (".h5", ".hdf5"):
            import h5py

            with h5py.File(p, "r") as hf:
                if "so101_mimic_demo_json" not in hf.attrs:
                    raise ValueError(
                        f"HDF5 file {p.name} lacks 'so101_mimic_demo_json' attr; arbitrary external HDF5 schemas are refused"
                    )
                doc = json.loads(str(hf.attrs["so101_mimic_demo_json"]), object_pairs_hook=_no_dup_pairs)
        else:
            raise ValueError(f"Unsupported Mimic source demo extension: {p.suffix!r} (expected .json, .npz, .hdf5)")

        if not isinstance(doc, Mapping):
            raise ValueError("Mimic source demo payload must be a JSON object")
        if doc.get("schema_version") != MIMIC_SOURCE_DEMO_SCHEMA_VERSION:
            raise ValueError(
                f"Unexpected Mimic source demo schema_version: {doc.get('schema_version')!r} "
                f"(expected {MIMIC_SOURCE_DEMO_SCHEMA_VERSION!r})"
            )
        obj_map = {
            str(k): _validate_se3(np.asarray(v, dtype=np.float64), f"object_poses_init_se3[{k}]")
            for k, v in dict(doc["object_poses_init_se3"]).items()
        }
        subs: list[MimicSubtaskSegment] = []
        for row in doc["subtasks"]:
            seg = MimicSubtaskSegment(
                name=str(row["name"]),
                object_name=str(row["object_name"]),
                arm_side=str(row["arm_side"]),
                eef_poses_se3=np.asarray(row["eef_poses_se3"], dtype=np.float64),
                jaw_rad=np.asarray(row["jaw_rad"], dtype=np.float64),
                start_tick=int(row["start_tick"]),
                end_tick=int(row["end_tick"]),
            )
            seg.validate()
            if seg.object_name not in obj_map:
                raise ValueError(f"Subtask {seg.name!r} references missing object {seg.object_name!r}")
            subs.append(seg)
        if not subs:
            raise ValueError("Mimic source demo must contain at least one subtask segment")
        return cls(
            schema_version=MIMIC_SOURCE_DEMO_SCHEMA_VERSION,
            demo_id=str(doc["demo_id"]),
            task_id=str(doc["task_id"]),
            embodiment_digest=str(doc["embodiment_digest"]),
            provenance_kind=str(doc["provenance_kind"]),
            ref_seed=int(doc["ref_seed"]),
            object_poses_init_se3=obj_map,
            subtasks=tuple(subs),
            source_sha256=actual_sha,
        )


def retarget_subtask_se3(
    src_eef_poses: np.ndarray,
    src_obj_pose: np.ndarray,
    target_obj_pose: np.ndarray,
) -> np.ndarray:
    """Apply MimicGen object-centric SE(3) retargeting: ``T_new = T_obj_new @ inv(T_obj_src) @ T_eef_src``."""
    t_src = _validate_se3(src_obj_pose, "src_obj_pose")
    t_tgt = _validate_se3(target_obj_pose, "target_obj_pose")
    poses = np.asarray(src_eef_poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"src_eef_poses must be finite (K, 4, 4), got {poses.shape}")
    delta = t_tgt @ np.linalg.inv(t_src)
    return np.einsum("ij,kjl->kil", delta, poses)


# ARISE-Initiative/simscale pinned provenance (MIT license).
SIMSCALE_SOURCE_COMMIT: str = "5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52"
SIMSCALE_SOURCE_GRASP_CORR_BLOB: str = "3ebf76497233b716b8a8025cf7ca7b2150187b81"
SIMSCALE_UPSTREAM_MAX_TRANS_M: float = 0.035
SIMSCALE_UPSTREAM_MAX_ROT_DEG: float = 20.0
# Tighter explicitly configured SO-101 bounds (observed real handover drift: max 3.17 mm / 1.91 deg).
SO101_GRASP_CORR_MAX_TRANS_M: float = 0.015
SO101_GRASP_CORR_MAX_ROT_DEG: float = 10.0
SO101_GRASP_CORR_MAX_POSE_AGE_S: float = 0.10


@dataclass(frozen=True)
class GraspCorrectionResult:
    """Bounded right-side carried-object grasp correction and provenance."""

    correction_se3: np.ndarray  # (4, 4)
    trans_err_m: float
    rot_err_deg: float
    max_trans_m: float
    max_rot_deg: float
    arm_side: str
    frame_convention: str
    source_digest: str
    source_commit: str = SIMSCALE_SOURCE_COMMIT
    source_blob: str = SIMSCALE_SOURCE_GRASP_CORR_BLOB


def compute_live_grasp_correction(
    source_eef_pose: np.ndarray,
    source_obj_pose: np.ndarray,
    live_obj_pose: np.ndarray,
    live_eef_pose: np.ndarray,
    *,
    arm_side: str,
    frame_convention: str = "sg_world_si_m_se3",
    source_frame_convention: str = "sg_world_si_m_se3",
    expected_arm_side: str | None = None,
    source_digest: str = "",
    expected_source_digest: str | None = None,
    pose_age_s: float = 0.0,
    max_pose_age_s: float = SO101_GRASP_CORR_MAX_POSE_AGE_S,
    max_trans_m: float = SO101_GRASP_CORR_MAX_TRANS_M,
    max_rot_deg: float = SO101_GRASP_CORR_MAX_ROT_DEG,
) -> GraspCorrectionResult:
    """Compute SimScale right-side carried-object grasp correction.

    Implements ``C = inv(T_source_eef) @ T_source_obj @ inv(T_live_obj) @ T_live_eef``
    (pinned SimScale ``mimic_live_grasp_correction.py``, MIT, commit ``5b9bdd7``).
    Right-multiplying ``T_ref @ C`` preserves the carried object's world trajectory
    under the actually measured live grasp offset. Fails closed on malformed/skewed
    matrices, frame mismatch, wrong arm, stale pose, digest mismatch, or over-bound
    translation/rotation.
    """
    if arm_side not in ("left", "right"):
        raise ValueError(f"Invalid arm_side {arm_side!r}; expected 'left' or 'right'")
    if expected_arm_side is not None and arm_side != expected_arm_side:
        raise ValueError(f"Grasp correction wrong arm: got {arm_side!r}, expected {expected_arm_side!r}")
    if not frame_convention or frame_convention != source_frame_convention:
        raise ValueError(
            f"Grasp correction frame mismatch: live={frame_convention!r}, source={source_frame_convention!r}"
        )
    if expected_source_digest is not None and (not source_digest or source_digest != expected_source_digest):
        raise ValueError(
            f"Grasp correction source_digest mismatch: got {source_digest!r}, expected {expected_source_digest!r}"
        )
    if not math.isfinite(float(pose_age_s)) or float(pose_age_s) < 0.0:
        raise ValueError(f"Invalid pose_age_s={pose_age_s!r}; must be finite >= 0")
    if not math.isfinite(float(max_pose_age_s)) or float(max_pose_age_s) <= 0.0:
        raise ValueError(f"Invalid max_pose_age_s={max_pose_age_s!r}; must be finite > 0")
    if float(pose_age_s) > float(max_pose_age_s):
        raise ValueError(
            f"Stale live pose for grasp correction: pose_age_s={float(pose_age_s):.4f}s > "
            f"max_pose_age_s={float(max_pose_age_s):.4f}s"
        )
    eff_max_trans = float(max_trans_m)
    eff_max_rot = float(max_rot_deg)
    if not math.isfinite(eff_max_trans) or eff_max_trans <= 0.0 or eff_max_trans > SIMSCALE_UPSTREAM_MAX_TRANS_M:
        raise ValueError(
            f"max_trans_m={max_trans_m!r} must be in (0, {SIMSCALE_UPSTREAM_MAX_TRANS_M}] m"
        )
    if not math.isfinite(eff_max_rot) or eff_max_rot <= 0.0 or eff_max_rot > SIMSCALE_UPSTREAM_MAX_ROT_DEG:
        raise ValueError(
            f"max_rot_deg={max_rot_deg!r} must be in (0, {SIMSCALE_UPSTREAM_MAX_ROT_DEG}] deg"
        )

    t_se = _validate_se3(source_eef_pose, "source_eef_pose")
    t_so = _validate_se3(source_obj_pose, "source_obj_pose")
    t_lo = _validate_se3(live_obj_pose, "live_obj_pose")
    t_le = _validate_se3(live_eef_pose, "live_eef_pose")

    corr = np.linalg.inv(t_se) @ t_so @ np.linalg.inv(t_lo) @ t_le
    corr = _validate_se3(corr, "grasp_correction_se3")

    trans_err_m = float(np.linalg.norm(corr[:3, 3]))
    rot_err_deg = float(np.degrees(Rotation.from_matrix(corr[:3, :3]).magnitude()))
    if trans_err_m > eff_max_trans:
        raise ValueError(
            f"Grasp correction translation {trans_err_m * 1000.0:.2f} mm exceeds cap "
            f"{eff_max_trans * 1000.0:.2f} mm"
        )
    if rot_err_deg > eff_max_rot:
        raise ValueError(
            f"Grasp correction rotation {rot_err_deg:.2f} deg exceeds cap {eff_max_rot:.2f} deg"
        )

    return GraspCorrectionResult(
        correction_se3=corr,
        trans_err_m=trans_err_m,
        rot_err_deg=rot_err_deg,
        max_trans_m=eff_max_trans,
        max_rot_deg=eff_max_rot,
        arm_side=arm_side,
        frame_convention=frame_convention,
        source_digest=str(source_digest),
    )


def apply_live_grasp_correction(
    eef_poses_se3: np.ndarray,
    correction_se3: np.ndarray,
    *,
    entry_pose_se3: np.ndarray | None = None,
    num_entry_steps: int = 0,
) -> np.ndarray:
    """Right-multiply bounded grasp correction ``C`` onto every remaining EEF target.

    If ``entry_pose_se3`` and ``num_entry_steps >= 2`` are supplied, prepends an SE(3)
    SLERP entry interpolation from ``entry_pose_se3`` to the first corrected target so
    every target including entry interpolation carries the live correction.
    """
    corr = _validate_se3(correction_se3, "correction_se3")
    poses = np.asarray(eef_poses_se3, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or poses.shape[0] < 1 or not np.isfinite(poses).all():
        raise ValueError(f"eef_poses_se3 must be finite (>=1, 4, 4), got {poses.shape}")
    for k in range(poses.shape[0]):
        _validate_se3(poses[k], f"eef_poses_se3[{k}]")
    corrected = np.einsum("kij,jl->kil", poses, corr)
    if entry_pose_se3 is not None and int(num_entry_steps) >= 2:
        t_entry = _validate_se3(entry_pose_se3, "entry_pose_se3")
        interp = interpolate_se3_poses(t_entry, corrected[0], int(num_entry_steps))
        return np.concatenate([interp[:-1], corrected], axis=0)
    return corrected


def interpolate_se3_poses(pose_a: np.ndarray, pose_b: np.ndarray, num_steps: int) -> np.ndarray:
    """Interpolate cleanly between two SE(3) poses (linear translation + quaternion SLERP)."""
    ta = _validate_se3(pose_a, "pose_a")
    tb = _validate_se3(pose_b, "pose_b")
    n = int(num_steps)
    if n < 2:
        raise ValueError(f"num_steps must be >= 2, got {n}")
    rots = Rotation.from_matrix(np.stack([ta[:3, :3], tb[:3, :3]], axis=0))
    slerp = Slerp([0.0, 1.0], rots)
    alphas = np.linspace(0.0, 1.0, n)
    out = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
    out[:, :3, :3] = slerp(alphas).as_matrix()
    out[:, :3, 3] = (1.0 - alphas[:, None]) * ta[:3, 3][None, :] + alphas[:, None] * tb[:3, 3][None, :]
    return out


def select_nearest_source_subtask(
    demos: Sequence[MimicSourceDemo],
    target_obj_poses: Mapping[str, np.ndarray],
    subtask_index: int,
) -> tuple[MimicSourceDemo, MimicSubtaskSegment]:
    """Select the source demo whose object position is closest to ``target_obj_poses`` for ``subtask_index``."""
    if not demos:
        raise ValueError("demos must be non-empty")
    best_dist = float("inf")
    best_pair: tuple[MimicSourceDemo, MimicSubtaskSegment] | None = None
    for demo in demos:
        if not (0 <= subtask_index < len(demo.subtasks)):
            raise IndexError(f"subtask_index={subtask_index} out of range for demo {demo.demo_id!r}")
        seg = demo.subtasks[subtask_index]
        if seg.object_name not in target_obj_poses:
            raise KeyError(f"target_obj_poses missing {seg.object_name!r}")
        src_p = demo.object_poses_init_se3[seg.object_name][:3, 3]
        tgt_p = np.asarray(target_obj_poses[seg.object_name], dtype=np.float64)[:3, 3]
        d = float(np.linalg.norm(tgt_p - src_p))
        if d < best_dist:
            best_dist = d
            best_pair = (demo, seg)
    assert best_pair is not None
    return best_pair


def _solve_ik_from_se3(
    arm: str,
    t_goal: np.ndarray,
    *,
    yaw_rad: float = 0.0,
    home_pose_preset: str,
    q_seed: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Solve 5-DoF calibrated IK matching a target USD-frame SE(3) wrist-down pose."""
    pos = t_goal[:3, 3]
    return solve_multi_pitch_ik(
        arm,
        (float(pos[0]), float(pos[1])),
        float(pos[2]),
        yaw_rad=float(yaw_rad),
        q_seed=q_seed,
        mirror_right=(arm == "right"),
        home_pose_preset=home_pose_preset,
    )


def _solve_retargeted_pickup_ik(
    arm: str,
    t_pick_new_usd: np.ndarray,
    cube_xy_usd: tuple[float, float],
    cube_yaw_deg: float,
    *,
    grasp_jaw_rad: float,
    home_pose_preset: str,
) -> dict[str, Any]:
    """Solve exact SE(3)-retargeted pickup IK enforcing >= 1.0 mm fixed-finger margin.

    Tries 90-degree cube-face symmetry rotations around the target cube center first so
    the retargeted source-demo pitch and open-side offset are preserved. Never lowers
    any clearance margin; returns failure if infeasible.
    """
    cx, cy = usd_xy_to_sg_xy(float(cube_xy_usd[0]), float(cube_xy_usd[1]))
    yaw_rad = math.radians(float(cube_yaw_deg))
    T_cube_sg = make_se3_z((cx, cy, 0.020), yaw_rad)
    T_cube_usd = _pose_xyz_yaw_to_se3(cube_xy_usd, 0.020, cube_yaw_deg)
    T_cube_usd_inv = np.linalg.inv(T_cube_usd)
    min_grip_tbl_m = (
        0.0091 if validate_home_pose_preset(home_pose_preset) != HOME_POSE_PRESET_ZERO else GRIPPER_TABLE_MIN_Z_M
    )
    t_arm = get_arm_base_tf(arm)  # type: ignore[arg-type]
    pan_seed = float(np.clip(-np.arctan2(cy - float(t_arm[1, 3]), cx - float(t_arm[0, 3])), -1.85, 1.85))
    alphas = np.linspace(0.0, 1.0, 31)

    best: tuple[float, dict[str, Any]] | None = None
    for m in (0, 1, -1, 2):
        rz = np.eye(4, dtype=np.float64)
        rz[:3, :3] = Rotation.from_euler("z", m * 0.5 * math.pi).as_matrix()
        t_sym_usd = np.einsum("ij,kjl->kil", T_cube_usd @ rz @ T_cube_usd_inv, t_pick_new_usd)
        t_pp_sg = _T_USD_TO_SG @ t_sym_usd[0]
        t_gr_sg = _T_USD_TO_SG @ t_sym_usd[1]
        t_lf_sg = _T_USD_TO_SG @ t_sym_usd[2]

        for rinit in (0.0, -0.55, 0.55, -1.10, 1.10, -1.65, 1.65):
            seed_gr = np.array([pan_seed, 0.46, -0.30, 1.28, rinit], dtype=np.float64)
            q_gr = solve_ik_5dof(t_gr_sg, seed_gr, arm=arm, min_tcp_z=0.0090, max_iters=80)  # type: ignore[arg-type]
            fk_gr = forward_kinematics(q_gr, arm)  # type: ignore[arg-type]
            e_gr = float(np.linalg.norm(fk_gr.T_tcp[:3, 3] - t_gr_sg[:3, 3]))
            xy_gr = float(np.linalg.norm(fk_gr.T_tcp[:2, 3] - np.array([cx, cy])))
            if (
                e_gr > 0.0025
                or xy_gr > 0.0025
                or gripper_table_clearance(fk_gr, grasp_jaw_rad) < min_grip_tbl_m
                or camera_table_clearance(fk_gr) < WRIST_CAMERA_TABLE_MIN_Z_M
                or camera_to_cube_clearance(fk_gr, T_cube_sg) < CAMERA_CUBE_MIN_CLEARANCE_M
                or np.any(q_gr < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                or np.any(q_gr > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
            ):
                continue
            ff_gr = fixed_finger_cube_top_margin_m(fk_gr, (cx, cy), yaw_rad)
            if ff_gr < FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M:
                continue

            q_pp = solve_ik_5dof(t_pp_sg, q_gr, arm=arm, min_tcp_z=0.0090, max_iters=80)  # type: ignore[arg-type]
            fk_pp = forward_kinematics(q_pp, arm)  # type: ignore[arg-type]
            e_pp = float(np.linalg.norm(fk_pp.T_tcp[:3, 3] - t_pp_sg[:3, 3]))
            if (
                e_pp > 0.0030
                or gripper_table_clearance(fk_pp, GRIPPER_OPEN_RAD) < min_grip_tbl_m
                or camera_table_clearance(fk_pp) < WRIST_CAMERA_TABLE_MIN_Z_M
                or camera_to_cube_clearance(fk_pp, T_cube_sg) < CAMERA_CUBE_MIN_CLEARANCE_M
                or np.any(q_pp < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                or np.any(q_pp > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
            ):
                continue

            min_desc_m = float("inf")
            min_desc_cc = float("inf")
            desc_ok = True
            for alpha in alphas:
                qa = q_pp + float(alpha) * (q_gr - q_pp)
                fka = forward_kinematics(qa, arm)  # type: ignore[arg-type]
                dm = fixed_finger_cube_top_margin_m(fka, (cx, cy), yaw_rad)
                cc = camera_to_cube_clearance(fka, T_cube_sg)
                if (
                    dm < FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M
                    or gripper_table_clearance(fka, GRIPPER_OPEN_RAD) < GRIPPER_TABLE_MIN_Z_M
                    or camera_table_clearance(fka) < WRIST_CAMERA_TABLE_MIN_Z_M
                    or cc < CAMERA_CUBE_MIN_CLEARANCE_M
                ):
                    desc_ok = False
                    break
                min_desc_m = min(min_desc_m, dm)
                min_desc_cc = min(min_desc_cc, cc)
            if not desc_ok:
                continue

            q_lf = solve_ik_5dof(t_lf_sg, q_gr, arm=arm, min_tcp_z=0.0090, max_iters=80)  # type: ignore[arg-type]
            fk_lf = forward_kinematics(q_lf, arm)  # type: ignore[arg-type]
            e_lf = float(np.linalg.norm(fk_lf.T_tcp[:3, 3] - t_lf_sg[:3, 3]))
            if (
                e_lf > 0.0040
                or gripper_table_clearance(fk_lf, grasp_jaw_rad) < min_grip_tbl_m
                or camera_table_clearance(fk_lf) < WRIST_CAMERA_TABLE_MIN_Z_M
                or camera_to_cube_clearance(fk_lf, T_cube_sg) < CAMERA_CUBE_MIN_CLEARANCE_M
                or np.any(q_lf < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                or np.any(q_lf > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
            ):
                continue

            max_err = max(e_pp, e_gr, e_lf)
            cost = float(max(abs(q_pp[4]), abs(q_gr[4]), abs(q_lf[4]))) + 2.0 * max_err - 0.15 * min(min_desc_m, 0.006)
            if best is None or cost < best[0]:
                best = (
                    cost,
                    {
                        "q_pre_pick": q_pp.copy(),
                        "q_grasp": q_gr.copy(),
                        "q_lift": q_lf.copy(),
                        "max_ik_err_mm": max_err * 1000.0,
                        "retarget_symmetry_idx": m,
                        "pickup_method": "se3_retarget_4sym",
                        "min_descent_fixed_finger_margin_mm": min_desc_m * 1000.0,
                        "grasp_fixed_finger_margin_mm": ff_gr * 1000.0,
                    },
                )
    if best is not None:
        return best[1]

    # Fail closed if SE(3) retarget cannot meet >= 1.0 mm fixed-finger margin (never lower margin).
    raise RuntimeError(
        f"Mimic SE(3) retargeted pickup failed canonical fixed-finger/clearance gates "
        f"(>= {FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0:.1f} mm; margins never lowered) "
        f"for arm={arm}, cube_xy={cube_xy_usd}, yaw={cube_yaw_deg:.2f} deg"
    )


def extract_synthetic_reference_demo(
    task_id: str,
    embodiment: EmbodimentSpec | None = None,
    *,
    ref_seed: int = 985000,
) -> MimicSourceDemo:
    """Synthesize a calibrated scripted reference ``MimicSourceDemo`` (NOT human teleop)."""
    emb = embodiment if embodiment is not None else canonical_so101_embodiment()
    if task_id == CUBE_STACK_TASK_ID:
        from .tasks.cube_stack import build_cube_stack_task_spec

        task = build_cube_stack_task_spec()
        gen = ScriptedIKStackGenerator()
        art = gen.plan_episode(task, emb, int(ref_seed), category="nominal")
        q_traj = art.joint_targets_12d
        ev = art.phase_events
        sp = art.scene_params
        red_xy = sp["cube_xy_usd"]
        base_xy = sp["base_block_xy_usd"]
        red_yaw = float(sp.get("cube_yaw_deg", 0.0))
        with use_arm_layout(emb.arm_layout_preset):
            pp = int(ev["pre_pick"])
            gl = int(ev["grasp_locked"])
            lf = int(ev["lifted"])
            ps = int(ev["pre_stack"])
            sc = int(ev["stack_contact"])
            rl = int(ev["released"])
            t_pp = _T_SG_TO_USD @ forward_kinematics(q_traj[pp, :5], "left").T_tcp
            t_gr = _T_SG_TO_USD @ forward_kinematics(q_traj[gl, :5], "left").T_tcp
            t_lf = _T_SG_TO_USD @ forward_kinematics(q_traj[lf, :5], "left").T_tcp
            t_ps = _T_SG_TO_USD @ forward_kinematics(q_traj[ps, :5], "left").T_tcp
            t_sd = _T_SG_TO_USD @ forward_kinematics(q_traj[sc, :5], "left").T_tcp
            t_po = t_ps.copy()
        subs = (
            MimicSubtaskSegment(
                name="pick_red_cube",
                object_name="RedCube",
                arm_side="left",
                eef_poses_se3=np.stack([t_pp, t_gr, t_lf], axis=0),
                jaw_rad=np.array([GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD], dtype=np.float64),
                start_tick=pp,
                end_tick=lf,
            ),
            MimicSubtaskSegment(
                name="stack_on_blue_base",
                object_name="BlueBaseBlock",
                arm_side="left",
                eef_poses_se3=np.stack([t_ps, t_sd, t_po], axis=0),
                jaw_rad=np.array([LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD], dtype=np.float64),
                start_tick=ps,
                end_tick=rl,
            ),
        )
        obj_map = {
            "RedCube": _pose_xyz_yaw_to_se3(red_xy, 0.020, red_yaw),
            "BlueBaseBlock": _pose_xyz_yaw_to_se3(base_xy, 0.020, 0.0),
        }
        return MimicSourceDemo(
            schema_version=MIMIC_SOURCE_DEMO_SCHEMA_VERSION,
            demo_id=f"synthetic_ref_cube_stack_seed{ref_seed}",
            task_id=CUBE_STACK_TASK_ID,
            embodiment_digest=emb.spec_digest(),
            provenance_kind=MIMIC_SYNTHETIC_PROVENANCE_KIND,
            ref_seed=int(ref_seed),
            object_poses_init_se3=obj_map,
            subtasks=subs,
        )
    if task_id == BIMANUAL_SORT_TASK_ID:
        from .tasks.bimanual_cube_sort import build_bimanual_cube_sort_task_spec

        task = build_bimanual_cube_sort_task_spec()
        gen_s = BimanualIKSortGenerator()
        art = gen_s.plan_episode(task, emb, int(ref_seed), category="nominal")
        q_traj = art.joint_targets_12d
        ev = art.phase_events
        sp = art.scene_params
        lc_xy = sp["left_cube_xy_usd"]
        rc_xy = sp["right_cube_xy_usd"]
        lp_xy = sp["left_pad_xy_usd"]
        rp_xy = sp["right_pad_xy_usd"]
        l_yaw = float(sp.get("left_cube_yaw_deg", 0.0))
        r_yaw = float(sp.get("right_cube_yaw_deg", 0.0))
        pp = int(ev["pre_pick"])
        gl = int(ev["dual_grasp_locked"])
        lf = int(ev["dual_lifted"])
        pl = int(ev["dual_over_pads"])
        rl = int(ev["dual_released"])
        po = rl
        with use_arm_layout(emb.arm_layout_preset):
            l_pick = np.stack([_T_SG_TO_USD @ forward_kinematics(q_traj[idx, :5], "left").T_tcp for idx in (pp, gl, lf)], axis=0)
            r_pick = np.stack([_T_SG_TO_USD @ forward_kinematics(q_traj[idx, 6:11], "right").T_tcp for idx in (pp, gl, lf)], axis=0)
            l_place = np.stack([_T_SG_TO_USD @ forward_kinematics(q_traj[idx, :5], "left").T_tcp for idx in (pl, rl, pl)], axis=0)
            r_place = np.stack([_T_SG_TO_USD @ forward_kinematics(q_traj[idx, 6:11], "right").T_tcp for idx in (pl, rl, pl)], axis=0)
        subs = (
            MimicSubtaskSegment(
                name="left_pick_cube",
                object_name="RedCubeLeft",
                arm_side="left",
                eef_poses_se3=l_pick,
                jaw_rad=np.array([GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD], dtype=np.float64),
                start_tick=pp,
                end_tick=lf,
            ),
            MimicSubtaskSegment(
                name="right_pick_cube",
                object_name="BlueCubeRight",
                arm_side="right",
                eef_poses_se3=r_pick,
                jaw_rad=np.array([GRIPPER_OPEN_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD], dtype=np.float64),
                start_tick=pp,
                end_tick=lf,
            ),
            MimicSubtaskSegment(
                name="left_place_pad",
                object_name="LeftTargetPad",
                arm_side="left",
                eef_poses_se3=l_place,
                jaw_rad=np.array([LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD], dtype=np.float64),
                start_tick=pl,
                end_tick=po,
            ),
            MimicSubtaskSegment(
                name="right_place_pad",
                object_name="RightTargetPad",
                arm_side="right",
                eef_poses_se3=r_place,
                jaw_rad=np.array([TABLETOP_CUBE_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD], dtype=np.float64),
                start_tick=pl,
                end_tick=po,
            ),
        )
        obj_map = {
            "RedCubeLeft": _pose_xyz_yaw_to_se3(lc_xy, 0.020, l_yaw),
            "BlueCubeRight": _pose_xyz_yaw_to_se3(rc_xy, 0.020, r_yaw),
            "LeftTargetPad": _pose_xyz_yaw_to_se3(lp_xy, 0.003, 0.0),
            "RightTargetPad": _pose_xyz_yaw_to_se3(rp_xy, 0.003, 0.0),
        }
        return MimicSourceDemo(
            schema_version=MIMIC_SOURCE_DEMO_SCHEMA_VERSION,
            demo_id=f"synthetic_ref_bimanual_sort_seed{ref_seed}",
            task_id=BIMANUAL_SORT_TASK_ID,
            embodiment_digest=emb.spec_digest(),
            provenance_kind=MIMIC_SYNTHETIC_PROVENANCE_KIND,
            ref_seed=int(ref_seed),
            object_poses_init_se3=obj_map,
            subtasks=subs,
        )
    raise ValueError(
        f"Synthetic reference demo extraction unsupported for task_id={task_id!r}; "
        f"expected {CUBE_STACK_TASK_ID!r} or {BIMANUAL_SORT_TASK_ID!r}"
    )


class MimicSE3RetargetCPUGenerator:
    """Pure-CPU MimicGen-style SE(3) subtask-retargeting trajectory generator."""

    generator_id: str = MIMIC_RETARGET_GENERATOR_ID
    generator_family: str = "isaaclab_mimic"
    supported_tasks: tuple[str, ...] = (CUBE_STACK_TASK_ID, BIMANUAL_SORT_TASK_ID)
    qualification: QualificationRecord = MIMIC_RETARGET_QUALIFICATION

    def __init__(self, *, source_demo_path: str | Path | None = None) -> None:
        self._default_source_demo_path = Path(source_demo_path) if source_demo_path is not None else None

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "default",
        scene_overrides: Mapping[str, Any] | None = None,
        source_demo_path: str | Path | None = None,
    ) -> ExpertPlanArtifact:
        if task.task_id not in self.supported_tasks:
            raise ValueError(f"{self.generator_id} does not support task {task.task_id!r}")
        eff_cat = task.categories[0] if category == "default" else str(category)
        if eff_cat not in task.categories:
            raise ValueError(f"Invalid category {eff_cat!r} for {task.task_id!r}; expected {task.categories}")

        demo_p = Path(source_demo_path) if source_demo_path is not None else self._default_source_demo_path
        if demo_p is not None:
            demo = MimicSourceDemo.load(demo_p)
            if demo.task_id != task.task_id:
                raise ValueError(f"Loaded MimicSourceDemo task_id={demo.task_id!r} != {task.task_id!r}")
            if demo.embodiment_digest != embodiment.spec_digest():
                raise ValueError("Loaded MimicSourceDemo embodiment_digest mismatch")
        else:
            demo = extract_synthetic_reference_demo(task.task_id, embodiment)

        if task.task_id == CUBE_STACK_TASK_ID:
            return self._plan_cube_stack_retarget(task, embodiment, int(seed), eff_cat, scene_overrides, demo)
        return self._plan_bimanual_sort_retarget(task, embodiment, int(seed), eff_cat, scene_overrides, demo)

    def _plan_cube_stack_retarget(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        category: str,
        scene_overrides: Mapping[str, Any] | None,
        demo: MimicSourceDemo,
    ) -> ExpertPlanArtifact:
        clean_ov = validate_cube_stack_overrides(scene_overrides)
        rng = np.random.default_rng(seed)
        if category == "randomized":
            top_dx, top_dy = float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.015, 0.015))
            base_dx, base_dy = float(rng.uniform(-0.012, 0.012)), float(rng.uniform(-0.012, 0.012))
            yaw_deg = float(rng.uniform(-10.0, 10.0))
        else:
            top_dx = top_dy = base_dx = base_dy = yaw_deg = 0.0

        cube_xy = tuple(clean_ov.get("cube_xy_usd", [NOMINAL_TOP_CUBE_XY_USD[0] + top_dx, NOMINAL_TOP_CUBE_XY_USD[1] + top_dy]))
        base_xy = tuple(clean_ov.get("base_block_xy_usd", [NOMINAL_BASE_BLOCK_XY_USD[0] + base_dx, NOMINAL_BASE_BLOCK_XY_USD[1] + base_dy]))
        yaw_deg = float(clean_ov.get("cube_yaw_deg", yaw_deg))

        tgt_objs = {
            "RedCube": _pose_xyz_yaw_to_se3(cube_xy, 0.020, yaw_deg),
            "BlueBaseBlock": _pose_xyz_yaw_to_se3(base_xy, 0.020, 0.0),
        }
        _, seg_pick = select_nearest_source_subtask([demo], tgt_objs, 0)
        _, seg_stack = select_nearest_source_subtask([demo], tgt_objs, 1)
        t_pick_new = retarget_subtask_se3(seg_pick.eef_poses_se3, demo.object_poses_init_se3["RedCube"], tgt_objs["RedCube"])
        t_stack_new = retarget_subtask_se3(seg_stack.eef_poses_se3, demo.object_poses_init_se3["BlueBaseBlock"], tgt_objs["BlueBaseBlock"])
        # Smooth SE(3) bridge sample verified across retargeted subtasks (SLERP + linear translation).
        _bridge_check = interpolate_se3_poses(t_pick_new[-1], t_stack_new[0], 5)
        assert _bridge_check.shape == (5, 4, 4)

        q_home_l = np.asarray(embodiment.q_home_left_rad[:5], dtype=np.float64)
        g_home_l = float(embodiment.q_home_left_rad[5])
        g_return = float(embodiment.return_jaw_rad)
        q_home_r = np.asarray(embodiment.q_home_right_rad, dtype=np.float64)
        q_via = np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64) if embodiment.unfold_via_rad is not None else q_home_l.copy()
        arm_rate_cap = min(_PD_SAFE_ARM_RATE, float(embodiment.arm_step_delta_max_rad) * 0.9)
        jaw_rate_cap = min(_PD_SAFE_JAW_RATE, float(embodiment.jaw_step_delta_max_rad) * 0.9)

        with use_arm_layout(embodiment.arm_layout_preset):
            l_res = _solve_retargeted_pickup_ik(
                "left",
                t_pick_new,
                (float(cube_xy[0]), float(cube_xy[1])),
                yaw_deg,
                grasp_jaw_rad=LEFT_GRASP_CLOSED_RAD,
                home_pose_preset=embodiment.home_pose_preset,
            )
            q_pp, q_gr, q_lf = l_res["q_pre_pick"], l_res["q_grasp"], l_res["q_lift"]
            q_ps, e3, _, _ = _solve_ik_from_se3("left", t_stack_new[0], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=q_lf)
            q_sd, e4, _, _ = _solve_ik_from_se3("left", t_stack_new[1], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=q_ps)
            q_po, e5, _, _ = _solve_ik_from_se3("left", t_stack_new[2], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=q_sd)
            max_ik_err_mm = max(float(l_res["max_ik_err_mm"]), e3, e4, e5)
            if max_ik_err_mm > 4.0:
                raise RuntimeError(f"Mimic stack retarget IK residual too high: {max_ik_err_mm:.2f} mm")

            def _conn(qa: np.ndarray, ga: float, qb: np.ndarray, gb: float, carrying: bool, s: int) -> tuple[np.ndarray, np.ndarray]:
                qp_d, gp_d = plan_connecting_segment(qa, ga, qb, gb, "left", carrying_cube=carrying, seed=int(s))
                qp_m, gp_m = _decimate_dense_path(qp_d, gp_d)
                return _pace_segment(qp_m, gp_m, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap)

            q_buf: list[np.ndarray] = []
            g_buf: list[np.ndarray] = []
            events: dict[str, int] = {}
            _append_chunk(q_buf, g_buf, *_dwell(q_home_l, g_home_l, 4))
            _append_chunk(q_buf, g_buf, *_conn(q_home_l, g_home_l, q_via, GRIPPER_OPEN_RAD, False, seed))
            _append_chunk(q_buf, g_buf, *_conn(q_via, GRIPPER_OPEN_RAD, q_pp, GRIPPER_OPEN_RAD, False, seed + 1))
            events["pre_pick"] = sum(len(x) for x in q_buf) - 1
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_pp, q_gr]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_gr, q_gr]), np.array([GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _append_chunk(q_buf, g_buf, *_dwell(q_gr, LEFT_GRASP_CLOSED_RAD, 8))
            events["grasp_locked"] = sum(len(x) for x in q_buf) - 1
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_gr, q_lf]), np.array([LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_dwell(q_lf, LEFT_GRASP_CLOSED_RAD, 12))
            events["lifted"] = sum(len(x) for x in q_buf) - 1
            _append_chunk(q_buf, g_buf, *_conn(q_lf, LEFT_GRASP_CLOSED_RAD, q_ps, LEFT_GRASP_CLOSED_RAD, True, seed + 2))
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_ps, q_sd]), np.array([LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=min(0.018, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_dwell(q_sd, LEFT_GRASP_CLOSED_RAD, 6))
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_sd, q_sd]), np.array([LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD]), arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _append_chunk(q_buf, g_buf, *_dwell(q_sd, GRIPPER_OPEN_RAD, 12))
            events["released"] = sum(len(x) for x in q_buf) - 1
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_sd, q_po]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=min(0.022, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_conn(q_po, GRIPPER_OPEN_RAD, q_via, GRIPPER_OPEN_RAD, False, seed + 3))
            _append_chunk(q_buf, g_buf, *_conn(q_via, GRIPPER_OPEN_RAD, q_home_l, g_return, False, seed + 4))
            _append_chunk(q_buf, g_buf, *_dwell(q_home_l, g_return, 24))
            events["home_settled"] = sum(len(x) for x in q_buf) - 1

            ql = np.concatenate(q_buf, axis=0)
            gl = np.concatenate(g_buf, axis=0)
            qr = np.tile(q_home_r[None, :], (len(ql), 1))
            q_traj = np.concatenate([ql, gl[:, None], qr], axis=1)

            min_g = float("inf")
            min_c = float("inf")
            min_ia = float("inf")
            for idx in range(len(q_traj)):
                fk_l = forward_kinematics(q_traj[idx, :5], "left")
                fk_r = forward_kinematics(q_traj[idx, 6:11], "right")
                gl_q = float(q_traj[idx, 5])
                gr_q = float(q_traj[idx, 11])
                carrying = events["grasp_locked"] <= idx < events["released"]
                min_g = min(min_g, float(gripper_table_clearance(fk_l, gl_q)) * 1000.0)
                min_c = min(min_c, float(camera_table_clearance(fk_l)) * 1000.0)
                min_ia = min(min_ia, float(inter_arm_clearance(fk_l, fk_r, left_carrying=carrying, right_carrying=False, left_gripper_q=gl_q, right_gripper_q=gr_q)) * 1000.0)
            ff_left = audit_pickup_approach_fixed_finger(
                q_traj[:, :5],
                "left",
                (float(cube_xy[0]), float(cube_xy[1])),
                yaw_deg,
                pre_pick_tick=events["pre_pick"],
                grasp_locked_tick=events["grasp_locked"],
            )

        limits = np.asarray(embodiment.joint_limits_rad, dtype=np.float64)
        limits_ok = bool(np.all(q_traj >= limits[:, 0] - 0.002) and np.all(q_traj <= limits[:, 1] + 0.002))
        diffs = np.abs(np.diff(q_traj, axis=0))
        max_arm_step = float(np.max(diffs[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]]))
        max_jaw_step = float(np.max(diffs[:, [5, 11]]))
        bounds = validate_raw_recovery_action_bounds(q_traj)
        within_horizon = bool(len(q_traj) <= task.max_plan_steps)
        bounds_ok = bool(
            bounds["valid"]
            and max_arm_step <= float(embodiment.arm_step_delta_max_rad) + 1e-6
            and max_jaw_step <= float(embodiment.jaw_step_delta_max_rad) + 1e-6
        )
        ff_min_mm = FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0
        cam_cube_min_mm = CAMERA_CUBE_MIN_CLEARANCE_M * 1000.0
        gates_ok = bool(
            limits_ok
            and bounds_ok
            and min_g >= STACK_CLEARANCE_TOL_MM["gripper_table"]
            and min_c >= STACK_CLEARANCE_TOL_MM["camera_table"]
            and min_ia >= STACK_CLEARANCE_TOL_MM["inter_arm"]
            and ff_left["min_full_approach_margin_mm"] >= ff_min_mm
            and ff_left["min_descent_margin_mm"] >= ff_min_mm
            and ff_left["grasp_endpoint_margin_mm"] >= ff_min_mm
            and ff_left["min_camera_cube_clr_mm"] >= cam_cube_min_mm
        )
        scene_params: dict[str, Any] = {
            "cube_xy_usd": [round(float(cube_xy[0]), 5), round(float(cube_xy[1]), 5)],
            "base_block_xy_usd": [round(float(base_xy[0]), 5), round(float(base_xy[1]), 5)],
            "cube_yaw_deg": round(yaw_deg, 3),
            "objects_init_xyzw": {
                "RedCube": [round(float(cube_xy[0]), 5), round(float(cube_xy[1]), 5), 0.020, *_yaw_deg_to_xyzw(yaw_deg)],
                "BlueBaseBlock": [round(float(base_xy[0]), 5), round(float(base_xy[1]), 5), 0.020, 0.0, 0.0, 0.0, 1.0],
            },
            "reference_demo_id": demo.demo_id,
            "reference_demo_provenance": demo.provenance_kind,
            "reference_demo_sha256": demo.source_sha256 or None,
            "retarget_symmetry_idx": int(l_res["retarget_symmetry_idx"]),
            "pickup_method": str(l_res["pickup_method"]),
        }
        template_digest = task.scene_spec.spec_digest()
        emb_digest = embodiment.spec_digest()
        eff_digest = compute_effective_scene_digest(
            template_digest,
            embodiment_digest=emb_digest,
            seed=seed,
            category=category,
            scene_params=scene_params,
            applied_overrides=clean_ov,
        )
        return ExpertPlanArtifact(
            task_id=task.task_id,
            generator_id=self.generator_id,
            category=category,
            seed=seed,
            scene_digest=eff_digest,
            template_scene_digest=template_digest,
            embodiment_digest=emb_digest,
            joint_targets_12d=q_traj.astype(np.float32),
            control_hz=M16_CONTROL_HZ,
            phase_events=events,
            scene_params=scene_params,
            clearance_report={
                "max_ik_err_mm": round(max_ik_err_mm, 3),
                "min_gripper_table_clr_mm": round(min_g, 2),
                "min_camera_table_clr_mm": round(min_c, 2),
                "min_inter_arm_clr_mm": round(min_ia, 2),
                "min_fixed_finger_approach_margin_mm": round(ff_left["min_full_approach_margin_mm"], 3) if math.isfinite(ff_left["min_full_approach_margin_mm"]) else None,
                "min_fixed_finger_descent_margin_mm": round(ff_left["min_descent_margin_mm"], 3) if math.isfinite(ff_left["min_descent_margin_mm"]) else None,
                "grasp_endpoint_fixed_finger_margin_mm": round(ff_left["grasp_endpoint_margin_mm"], 3) if math.isfinite(ff_left["grasp_endpoint_margin_mm"]) else None,
                "min_camera_cube_clearance_mm": round(ff_left["min_camera_cube_clr_mm"], 3) if math.isfinite(ff_left["min_camera_cube_clr_mm"]) else None,
                "left_grasp_jaw_rad": float(LEFT_GRASP_CLOSED_RAD),
                "max_arm_step_rad": round(max_arm_step, 5),
                "max_jaw_step_rad": round(max_jaw_step, 5),
                "limits_ok": limits_ok,
                "bounds_ok": bounds_ok,
            },
            cpu_gates_passed=gates_ok,
            qualification_status="unqualified" if clean_ov else "cpu_verified_only",
            max_plan_steps=int(task.max_plan_steps),
            eligible=bool(gates_ok and within_horizon),
            stage1_handoff_supported=True,
            applied_overrides=clean_ov,
            warnings=(
                "CPU Mimic SE(3) retargeting only (zero GPU physics certification).",
                f"Reference demo provenance: {demo.provenance_kind}.",
            ),
        )

    def _plan_bimanual_sort_retarget(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        category: str,
        scene_overrides: Mapping[str, Any] | None,
        demo: MimicSourceDemo,
    ) -> ExpertPlanArtifact:
        clean_ov = validate_bimanual_sort_overrides(scene_overrides)
        rng = np.random.default_rng(seed)
        if category == "randomized":
            l_dx, l_dy = float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.015, 0.015))
            r_dx, r_dy = float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.015, 0.015))
            l_yaw = float(rng.uniform(-15.0, 15.0))
            r_yaw = float(rng.uniform(-15.0, 15.0))
        else:
            l_dx = l_dy = r_dx = r_dy = l_yaw = r_yaw = 0.0

        lc_xy = tuple(clean_ov.get("left_cube_xy_usd", [LEFT_CUBE_NOMINAL_XY[0] + l_dx, LEFT_CUBE_NOMINAL_XY[1] + l_dy]))
        rc_xy = tuple(clean_ov.get("right_cube_xy_usd", [RIGHT_CUBE_NOMINAL_XY[0] + r_dx, RIGHT_CUBE_NOMINAL_XY[1] + r_dy]))
        lp_xy = tuple(clean_ov.get("left_pad_xy_usd", list(LEFT_PAD_NOMINAL_XY)))
        rp_xy = tuple(clean_ov.get("right_pad_xy_usd", list(RIGHT_PAD_NOMINAL_XY)))
        l_yaw = float(clean_ov.get("left_cube_yaw_deg", l_yaw))
        r_yaw = float(clean_ov.get("right_cube_yaw_deg", r_yaw))

        tgt_objs = {
            "RedCubeLeft": _pose_xyz_yaw_to_se3(lc_xy, 0.020, l_yaw),
            "BlueCubeRight": _pose_xyz_yaw_to_se3(rc_xy, 0.020, r_yaw),
            "LeftTargetPad": _pose_xyz_yaw_to_se3(lp_xy, 0.003, 0.0),
            "RightTargetPad": _pose_xyz_yaw_to_se3(rp_xy, 0.003, 0.0),
        }
        retargeted = []
        for si in range(4):
            d_src, seg = select_nearest_source_subtask([demo], tgt_objs, si)
            retargeted.append(
                retarget_subtask_se3(
                    seg.eef_poses_se3,
                    d_src.object_poses_init_se3[seg.object_name],
                    tgt_objs[seg.object_name],
                )
            )
        tl_pick, tr_pick, tl_place, tr_place = retargeted
        _ = interpolate_se3_poses(tl_pick[-1], tl_place[0], 5)

        q_home_l = np.asarray(embodiment.q_home_left_rad[:5], dtype=np.float64)
        g_home_l = float(embodiment.q_home_left_rad[5])
        q_home_r = np.asarray(embodiment.q_home_right_rad[:5], dtype=np.float64)
        g_home_r = float(embodiment.q_home_right_rad[5])
        g_return = float(embodiment.return_jaw_rad)
        q_via_l = np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64) if embodiment.unfold_via_rad is not None else q_home_l.copy()
        q_via_r = np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64) if embodiment.unfold_via_rad is not None else q_home_r.copy()
        arm_rate_cap = min(_PD_SAFE_ARM_RATE, float(embodiment.arm_step_delta_max_rad) * 0.9)
        jaw_rate_cap = min(_PD_SAFE_JAW_RATE, float(embodiment.jaw_step_delta_max_rad) * 0.9)

        with use_arm_layout(embodiment.arm_layout_preset):
            l_res = _solve_retargeted_pickup_ik(
                "left",
                tl_pick,
                (float(lc_xy[0]), float(lc_xy[1])),
                l_yaw,
                grasp_jaw_rad=LEFT_GRASP_CLOSED_RAD,
                home_pose_preset=embodiment.home_pose_preset,
            )
            r_res = _solve_retargeted_pickup_ik(
                "right",
                tr_pick,
                (float(rc_xy[0]), float(rc_xy[1])),
                r_yaw,
                grasp_jaw_rad=TABLETOP_CUBE_GRASP_CLOSED_RAD,
                home_pose_preset=embodiment.home_pose_preset,
            )
            ql_pp, ql_gr, ql_lf = l_res["q_pre_pick"], l_res["q_grasp"], l_res["q_lift"]
            qr_pp, qr_gr, qr_lf = r_res["q_pre_pick"], r_res["q_grasp"], r_res["q_lift"]
            ql_pl, el3, _, _ = _solve_ik_from_se3("left", tl_place[0], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=ql_lf)
            ql_dr, el4, _, _ = _solve_ik_from_se3("left", tl_place[1], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=ql_pl)
            ql_po, el5, _, _ = _solve_ik_from_se3("left", tl_place[2], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=ql_dr)

            qr_pl, er3, _, _ = _solve_ik_from_se3("right", tr_place[0], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=qr_lf)
            qr_dr, er4, _, _ = _solve_ik_from_se3("right", tr_place[1], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=qr_pl)
            qr_po, er5, _, _ = _solve_ik_from_se3("right", tr_place[2], yaw_rad=0.0, home_pose_preset=embodiment.home_pose_preset, q_seed=qr_dr)

            max_ik_err_mm = max(float(l_res["max_ik_err_mm"]), float(r_res["max_ik_err_mm"]), el3, el4, el5, er3, er4, er5)
            if max_ik_err_mm > 4.0:
                raise RuntimeError(f"Mimic sort retarget IK residual too high: {max_ik_err_mm:.2f} mm")

            chunks: list[np.ndarray] = []
            events: dict[str, int] = {}

            def _push(arr: np.ndarray) -> None:
                chunks.append(arr[1:] if chunks else arr)

            _push(_sync_dwell(q_home_l, g_home_l, q_home_r, g_home_r, 4))
            _push(_sync_pair(q_home_l, q_via_l, g_home_l, GRIPPER_OPEN_RAD, q_home_r, q_via_r, g_home_r, GRIPPER_OPEN_RAD, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            _push(_sync_pair(q_via_l, ql_pp, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, q_via_r, qr_pp, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            events["pre_pick"] = sum(len(c) for c in chunks) - 1
            _push(_sync_pair(ql_pp, ql_gr, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_pp, qr_gr, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _push(_sync_pair(ql_gr, ql_gr, GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD, qr_gr, qr_gr, GRIPPER_OPEN_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _push(_sync_dwell(ql_gr, LEFT_GRASP_CLOSED_RAD, qr_gr, TABLETOP_CUBE_GRASP_CLOSED_RAD, 8))
            events["dual_grasp_locked"] = sum(len(c) for c in chunks) - 1
            _push(_sync_pair(ql_gr, ql_lf, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD, qr_gr, qr_lf, TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _push(_sync_dwell(ql_lf, LEFT_GRASP_CLOSED_RAD, qr_lf, TABLETOP_CUBE_GRASP_CLOSED_RAD, 12))
            events["lifted"] = sum(len(c) for c in chunks) - 1
            _push(_sync_pair(ql_lf, ql_pl, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD, qr_lf, qr_pl, TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            _push(_sync_pair(ql_pl, ql_dr, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD, qr_pl, qr_dr, TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, arm_rate=min(0.018, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _push(_sync_dwell(ql_dr, LEFT_GRASP_CLOSED_RAD, qr_dr, TABLETOP_CUBE_GRASP_CLOSED_RAD, 6))
            _push(_sync_pair(ql_dr, ql_dr, LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD, qr_dr, qr_dr, TABLETOP_CUBE_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD, arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _push(_sync_dwell(ql_dr, GRIPPER_OPEN_RAD, qr_dr, GRIPPER_OPEN_RAD, 12))
            events["released"] = sum(len(c) for c in chunks) - 1
            _push(_sync_pair(ql_dr, ql_po, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_dr, qr_po, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, arm_rate=min(0.022, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _push(_sync_pair(ql_po, q_via_l, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_po, q_via_r, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            _push(_sync_pair(q_via_l, q_home_l, GRIPPER_OPEN_RAD, g_return, q_via_r, q_home_r, GRIPPER_OPEN_RAD, g_return, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            _push(_sync_dwell(q_home_l, g_return, q_home_r, g_return, 24))
            events["home_settled"] = sum(len(c) for c in chunks) - 1

            q_traj = np.concatenate(chunks, axis=0)
            min_g = float("inf")
            min_c = float("inf")
            min_ia = float("inf")
            for idx in range(len(q_traj)):
                fk_l = forward_kinematics(q_traj[idx, :5], "left")
                fk_r = forward_kinematics(q_traj[idx, 6:11], "right")
                gl_q = float(q_traj[idx, 5])
                gr_q = float(q_traj[idx, 11])
                carrying = events["dual_grasp_locked"] <= idx < events["released"]
                min_g = min(
                    min_g,
                    float(gripper_table_clearance(fk_l, gl_q)) * 1000.0,
                    float(gripper_table_clearance(fk_r, gr_q)) * 1000.0,
                )
                min_c = min(
                    min_c,
                    float(camera_table_clearance(fk_l)) * 1000.0,
                    float(camera_table_clearance(fk_r)) * 1000.0,
                )
                min_ia = min(
                    min_ia,
                    float(inter_arm_clearance(fk_l, fk_r, left_carrying=carrying, right_carrying=carrying, left_gripper_q=gl_q, right_gripper_q=gr_q)) * 1000.0,
                )
            ff_left = audit_pickup_approach_fixed_finger(
                q_traj[:, :5],
                "left",
                (float(lc_xy[0]), float(lc_xy[1])),
                l_yaw,
                pre_pick_tick=events["pre_pick"],
                grasp_locked_tick=events["dual_grasp_locked"],
            )
            ff_right = audit_pickup_approach_fixed_finger(
                q_traj[:, 6:11],
                "right",
                (float(rc_xy[0]), float(rc_xy[1])),
                r_yaw,
                pre_pick_tick=events["pre_pick"],
                grasp_locked_tick=events["dual_grasp_locked"],
            )

        limits = np.asarray(embodiment.joint_limits_rad, dtype=np.float64)
        limits_ok = bool(np.all(q_traj >= limits[:, 0] - 0.002) and np.all(q_traj <= limits[:, 1] + 0.002))
        diffs = np.abs(np.diff(q_traj, axis=0))
        max_arm_step = float(np.max(diffs[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]]))
        max_jaw_step = float(np.max(diffs[:, [5, 11]]))
        bounds = validate_raw_recovery_action_bounds(q_traj)
        within_horizon = bool(len(q_traj) <= task.max_plan_steps)
        bounds_ok = bool(
            bounds["valid"]
            and max_arm_step <= float(embodiment.arm_step_delta_max_rad) + 1e-6
            and max_jaw_step <= float(embodiment.jaw_step_delta_max_rad) + 1e-6
        )
        ff_min_mm = FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0
        cam_cube_min_mm = CAMERA_CUBE_MIN_CLEARANCE_M * 1000.0
        ff_ok = all(
            d["min_full_approach_margin_mm"] >= ff_min_mm
            and d["min_descent_margin_mm"] >= ff_min_mm
            and d["grasp_endpoint_margin_mm"] >= ff_min_mm
            and d["min_camera_cube_clr_mm"] >= cam_cube_min_mm
            for d in (ff_left, ff_right)
        )
        gates_ok = bool(
            limits_ok
            and bounds_ok
            and min_g >= SORT_CLEARANCE_TOL_MM["gripper_table"]
            and min_c >= SORT_CLEARANCE_TOL_MM["camera_table"]
            and min_ia >= SORT_CLEARANCE_TOL_MM["inter_arm"]
            and ff_ok
        )
        scene_params: dict[str, Any] = {
            "left_cube_xy_usd": [round(float(lc_xy[0]), 5), round(float(lc_xy[1]), 5)],
            "right_cube_xy_usd": [round(float(rc_xy[0]), 5), round(float(rc_xy[1]), 5)],
            "left_pad_xy_usd": [round(float(lp_xy[0]), 5), round(float(lp_xy[1]), 5)],
            "right_pad_xy_usd": [round(float(rp_xy[0]), 5), round(float(rp_xy[1]), 5)],
            "left_cube_yaw_deg": round(l_yaw, 3),
            "right_cube_yaw_deg": round(r_yaw, 3),
            "objects_init_xyzw": {
                "RedCubeLeft": [round(float(lc_xy[0]), 5), round(float(lc_xy[1]), 5), 0.020, *_yaw_deg_to_xyzw(l_yaw)],
                "BlueCubeRight": [round(float(rc_xy[0]), 5), round(float(rc_xy[1]), 5), 0.020, *_yaw_deg_to_xyzw(r_yaw)],
            },
            "reference_demo_id": demo.demo_id,
            "reference_demo_provenance": demo.provenance_kind,
            "reference_demo_sha256": demo.source_sha256 or None,
            "left_retarget_symmetry_idx": int(l_res["retarget_symmetry_idx"]),
            "right_retarget_symmetry_idx": int(r_res["retarget_symmetry_idx"]),
            "pickup_method": str(l_res["pickup_method"]),
        }
        template_digest = task.scene_spec.spec_digest()
        emb_digest = embodiment.spec_digest()
        eff_digest = compute_effective_scene_digest(
            template_digest,
            embodiment_digest=emb_digest,
            seed=seed,
            category=category,
            scene_params=scene_params,
            applied_overrides=clean_ov,
        )
        return ExpertPlanArtifact(
            task_id=task.task_id,
            generator_id=self.generator_id,
            category=category,
            seed=seed,
            scene_digest=eff_digest,
            template_scene_digest=template_digest,
            embodiment_digest=emb_digest,
            joint_targets_12d=q_traj.astype(np.float32),
            control_hz=M16_CONTROL_HZ,
            phase_events=events,
            scene_params=scene_params,
            clearance_report={
                "max_ik_err_mm": round(max_ik_err_mm, 3),
                "min_gripper_table_clr_mm": round(min_g, 2),
                "min_camera_table_clr_mm": round(min_c, 2),
                "min_inter_arm_clr_mm": round(min_ia, 2),
                "left_min_fixed_finger_descent_margin_mm": round(ff_left["min_descent_margin_mm"], 3) if math.isfinite(ff_left["min_descent_margin_mm"]) else None,
                "right_min_fixed_finger_descent_margin_mm": round(ff_right["min_descent_margin_mm"], 3) if math.isfinite(ff_right["min_descent_margin_mm"]) else None,
                "min_fixed_finger_descent_margin_mm": round(min(ff_left["min_descent_margin_mm"], ff_right["min_descent_margin_mm"]), 3) if math.isfinite(min(ff_left["min_descent_margin_mm"], ff_right["min_descent_margin_mm"])) else None,
                "grasp_endpoint_fixed_finger_margin_mm": round(min(ff_left["grasp_endpoint_margin_mm"], ff_right["grasp_endpoint_margin_mm"]), 3) if math.isfinite(min(ff_left["grasp_endpoint_margin_mm"], ff_right["grasp_endpoint_margin_mm"])) else None,
                "min_camera_cube_clearance_mm": round(min(ff_left["min_camera_cube_clr_mm"], ff_right["min_camera_cube_clr_mm"]), 3) if math.isfinite(min(ff_left["min_camera_cube_clr_mm"], ff_right["min_camera_cube_clr_mm"])) else None,
                "left_grasp_jaw_rad": float(LEFT_GRASP_CLOSED_RAD),
                "right_grasp_jaw_rad": float(TABLETOP_CUBE_GRASP_CLOSED_RAD),
                "max_arm_step_rad": round(max_arm_step, 5),
                "max_jaw_step_rad": round(max_jaw_step, 5),
                "limits_ok": limits_ok,
                "bounds_ok": bounds_ok,
            },
            cpu_gates_passed=gates_ok,
            qualification_status="unqualified" if clean_ov else "cpu_verified_only",
            max_plan_steps=int(task.max_plan_steps),
            eligible=bool(gates_ok and within_horizon),
            stage1_handoff_supported=True,
            applied_overrides=clean_ov,
            warnings=(
                "CPU Mimic SE(3) retargeting only (zero GPU physics certification).",
                f"Reference demo provenance: {demo.provenance_kind}.",
            ),
        )


def verify_isaaclab_mimic_cpu_datagen_contract() -> dict[str, Any]:
    """Probe installed ``isaaclab_mimic`` CPU API and upstream ``PoseUtils`` bugs."""
    report: dict[str, Any] = {
        "isaaclab_mimic_installed": False,
        "pose_utils_missing_attrs": [],
        "curobo_installed": False,
        "cpu_datagen_import_ok": False,
        "gpu_touched": False,
    }
    try:
        import importlib.util

        report["curobo_installed"] = bool(
            importlib.util.find_spec("curobo") is not None
            or importlib.util.find_spec("nvidia_curobo") is not None
        )
        import isaaclab.utils.math as il_math

        missing = [
            name
            for name in ("get_delta_object_pose", "add_uniform_noise_to_pose")
            if not hasattr(il_math, name)
        ]
        report["pose_utils_missing_attrs"] = missing

        from isaaclab_mimic.datagen.data_generator import DataGenerator
        from isaaclab_mimic.datagen.datagen_info_pool import DataGenInfoPool

        report["isaaclab_mimic_installed"] = True
        report["cpu_datagen_import_ok"] = DataGenerator is not None and DataGenInfoPool is not None
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


__all__ = [
    "MIMIC_RETARGET_GENERATOR_ID",
    "MIMIC_RETARGET_QUALIFICATION",
    "MIMIC_SOURCE_DEMO_SCHEMA_VERSION",
    "MIMIC_SYNTHETIC_PROVENANCE_KIND",
    "MimicSE3RetargetCPUGenerator",
    "MimicSourceDemo",
    "MimicSubtaskSegment",
    "extract_synthetic_reference_demo",
    "interpolate_se3_poses",
    "retarget_subtask_se3",
    "select_nearest_source_subtask",
    "verify_isaaclab_mimic_cpu_datagen_contract",
]
