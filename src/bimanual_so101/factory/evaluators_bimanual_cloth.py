"""Pure-CPU 60 Hz deformable cloth fold evaluator for ``bimanual_cloth_fold_v1``.

Clean-room original implementation (zero Kit, Torch, CUDA, or legacy ``cloth_folding.py``
imports). Evaluates strictly from explicit ``DeformableClothFrame`` observations with
``require_measured_kinematics=True``:
  1. Verifies BOTH left and right separated bilateral pinch contacts (>= 0.10 m span,
     >= 0.05 N on fixed finger AND moving jaw on strictly disjoint corner vertex sets).
  2. Verifies continuous inter-pinch tension bounds during transport and fold
     (rejects slack collapse below ``1 - max_slack`` or over-stretch tearing above
     ``1 + max_stretch``).
  3. Computes final folded IoU / area coverage, corner-pair alignment error,
     edge-symmetry error, and crease / layer flatness, rejecting misaligned or
     low-coverage folds.
  4. Enforces SO-101 torque, speed, joint-limit, forbidden-contact, and wrist-camera
     clearance guards, post-release settle dwell, and folded-home retreat dwell.
  5. Attaches explicit ``pinch_feasibility_hold`` (``pinch_physically_possible=False``)
     and ``deformable_solver_hold`` metadata on every evaluation summary.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bimanual_so101.core.home_poses import home_pose_q_2x6, validate_home_pose_preset
from bimanual_so101.core.task_contract import (
    STRICT_EFFORT_LIMIT_NM,
    STRICT_HOME_TOL_DEG,
    STRICT_SPEED_LIMIT_RAD_S,
    STRICT_WRIST_CAM_CLEARANCE_M,
)
from bimanual_so101.factory.tasks.bimanual_cloth_fold import (
    BIMANUAL_CLOTH_DEFAULT_MAX_SLACK,
    BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH,
    BIMANUAL_CLOTH_MIN_PINCH_SPAN_M,
    BIMANUAL_CLOTH_OWNERSHIP_METADATA,
    BIMANUAL_CLOTH_PRIM_NAME,
    ClothMeshTemplate,
    build_deformable_solver_hold,
    build_pinch_feasibility_hold,
)


def _normalize_limits_2x6x2(limits: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(limits, dtype=np.float64)
    if arr.shape == (6, 2):
        return np.stack([arr, arr], axis=0)
    if arr.shape == (12, 2):
        return arr.reshape(2, 6, 2)
    if arr.shape == (2, 6, 2):
        return arr.copy()
    raise ValueError(f"Expected joint limits shape (6, 2), (12, 2), or (2, 6, 2), got {arr.shape}")


@dataclass
class DeformableClothFrame:
    """Explicit 60 Hz deformable cloth + dual-arm SO-101 physics frame contract."""

    t_s: float
    cloth_vertices_m: np.ndarray  # (N, 3) USD env-local SI meters
    cloth_faces: np.ndarray  # (F, 3) int triangle vertex indices
    pinch_anchors_m: np.ndarray  # (2, 3) [left_anchor_xyz, right_anchor_xyz]
    pinch_vertex_indices: tuple[tuple[int, ...], tuple[int, ...]]  # (left_ids, right_ids)
    pinch_contact_forces_n: np.ndarray  # (2, 2) [[L_fixed, L_jaw], [R_fixed, R_jaw]] N
    q: np.ndarray  # (2, 6) rad
    qd: np.ndarray  # (2, 6) rad/s
    target: np.ndarray  # (2, 6) rad
    effort: np.ndarray  # (2, 6) N*m
    gravity: np.ndarray  # (2, 6) N*m
    tcp: np.ndarray  # (2, 4, 4) SE(3)
    desired_tcp: np.ndarray  # (2, 4, 4) SE(3)
    wrist: np.ndarray  # (2, 3)
    contacts: tuple[tuple[str, str, float], ...] = ()
    wrist_cam_clearance_m: np.ndarray | None = None  # (2,) [left, right] housing AABB Z clearance m
    cloth_velocities_mps: np.ndarray | None = None  # optional (N, 3) vertex velocities m/s
    table_contact_force_n: float = 0.0

    def validate(
        self,
        *,
        require_measured_kinematics: bool = True,
        expected_num_vertices: int | None = None,
        expected_num_faces: int | None = None,
    ) -> None:
        if not np.isfinite(self.t_s):
            raise ValueError("nonfinite_physics_observation:t_s")

        verts = np.asarray(self.cloth_vertices_m, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 9 or not np.isfinite(verts).all():
            raise ValueError(f"invalid_cloth_vertices:shape={verts.shape}")
        n_verts = int(verts.shape[0])
        if expected_num_vertices is not None and n_verts != int(expected_num_vertices):
            raise ValueError(f"cloth_vertex_count_mismatch:{n_verts}!={expected_num_vertices}")

        faces = np.asarray(self.cloth_faces)
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or faces.shape[0] < 2
            or not np.issubdtype(faces.dtype, np.integer)
        ):
            raise ValueError(f"invalid_cloth_faces:shape={faces.shape},dtype={faces.dtype}")
        if expected_num_faces is not None and int(faces.shape[0]) != int(expected_num_faces):
            raise ValueError(f"cloth_face_count_mismatch:{faces.shape[0]}!={expected_num_faces}")
        if int(np.min(faces)) < 0 or int(np.max(faces)) >= n_verts:
            raise ValueError("cloth_face_vertex_index_out_of_range")
        if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])):
            raise ValueError("degenerate_cloth_face_indices")

        if self.cloth_velocities_mps is not None:
            vels = np.asarray(self.cloth_velocities_mps, dtype=np.float64)
            if vels.shape != (n_verts, 3) or not np.isfinite(vels).all():
                raise ValueError(f"invalid_cloth_velocities:shape={vels.shape}")

        anchors = np.asarray(self.pinch_anchors_m, dtype=np.float64)
        if anchors.shape != (2, 3) or not np.isfinite(anchors).all():
            raise ValueError(f"invalid_pinch_anchors:shape={anchors.shape}")

        if not isinstance(self.pinch_vertex_indices, (tuple, list)) or len(self.pinch_vertex_indices) != 2:
            raise ValueError("invalid_pinch_vertex_indices:expected_2_tuple")
        for arm_idx, id_seq in enumerate(self.pinch_vertex_indices):
            for vid in id_seq:
                if isinstance(vid, bool) or not isinstance(vid, (int, np.integer)):
                    raise ValueError(f"invalid_pinch_vertex_id:arm={arm_idx}")
                if not (0 <= int(vid) < n_verts):
                    raise ValueError(f"pinch_vertex_id_out_of_range:arm={arm_idx},vid={vid}")

        pf = np.asarray(self.pinch_contact_forces_n, dtype=np.float64)
        if pf.shape != (2, 2) or not np.isfinite(pf).all():
            raise ValueError(f"invalid_pinch_contact_forces:shape={pf.shape}")
        if np.any(pf < 0.0):
            raise ValueError("negative_pinch_contact_force")

        if not np.isfinite(self.table_contact_force_n) or float(self.table_contact_force_n) < 0.0:
            raise ValueError("invalid_table_contact_force")

        expected_shapes = {
            "q": (2, 6),
            "qd": (2, 6),
            "target": (2, 6),
            "effort": (2, 6),
            "gravity": (2, 6),
            "tcp": (2, 4, 4),
            "desired_tcp": (2, 4, 4),
            "wrist": (2, 3),
        }
        for name, exp_shape in expected_shapes.items():
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.shape != exp_shape or not np.isfinite(arr).all():
                raise ValueError(f"invalid_physics_shape_or_nonfinite:{name}")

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
                    if (
                        float(np.max(np.abs(rot.T @ rot - eye3))) > 1e-2
                        or abs(float(np.linalg.det(rot)) - 1.0) > 1e-2
                    ):
                        raise ValueError(f"invalid_se3_rotation:{label}")
            if np.allclose(self.wrist[0], 0.0) or np.allclose(self.wrist[1], 0.0):
                raise ValueError("placeholder_uncalibrated_kinematics:wrist_zeros")

        for src, dst, force in self.contacts:
            if not isinstance(src, str) or not isinstance(dst, str) or not np.isfinite(force) or float(force) < 0.0:
                raise ValueError(f"invalid_contact_entry:{src}:{dst}")


def _triangle_coverage_grid(
    pts_xy: np.ndarray,
    faces: np.ndarray,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    *,
    grid_n: int = 72,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute orientation-invariant 2D union mask of projected cloth triangles."""
    xs = np.linspace(float(x_bounds[0]), float(x_bounds[1]), int(grid_n), dtype=np.float64)
    ys = np.linspace(float(y_bounds[0]), float(y_bounds[1]), int(grid_n), dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    mask = np.zeros_like(gx, dtype=bool)

    tris = pts_xy[faces]  # (F, 3, 2)
    a = tris[:, 0, :]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

    # Bounding-box-pruned half-space edge test per triangle (orientation-invariant).
    valid_idx = np.where(np.abs(area2) > 1e-12)[0]
    x_step = (xs[-1] - xs[0]) / max(1, int(grid_n) - 1)
    y_step = (ys[-1] - ys[0]) / max(1, int(grid_n) - 1)
    for fi in valid_idx:
        ax, ay = float(a[fi, 0]), float(a[fi, 1])
        bx, by = float(b[fi, 0]), float(b[fi, 1])
        cx, cy = float(c[fi, 0]), float(c[fi, 1])
        tx_min = min(ax, bx, cx)
        tx_max = max(ax, bx, cx)
        ty_min = min(ay, by, cy)
        ty_max = max(ay, by, cy)
        c0 = max(0, int(np.floor((tx_min - xs[0]) / x_step)))
        c1 = min(int(grid_n) - 1, int(np.ceil((tx_max - xs[0]) / x_step)))
        r0 = max(0, int(np.floor((ty_min - ys[0]) / y_step)))
        r1 = min(int(grid_n) - 1, int(np.ceil((ty_max - ys[0]) / y_step)))
        if c0 > c1 or r0 > r1:
            continue
        sub_x = gx[r0 : r1 + 1, c0 : c1 + 1]
        sub_y = gy[r0 : r1 + 1, c0 : c1 + 1]
        e0 = (bx - ax) * (sub_y - ay) - (by - ay) * (sub_x - ax)
        e1 = (cx - bx) * (sub_y - by) - (cy - by) * (sub_x - bx)
        e2 = (ax - cx) * (sub_y - cy) - (ay - cy) * (sub_x - cx)
        if area2[fi] > 0.0:
            inside = (e0 >= -1e-9) & (e1 >= -1e-9) & (e2 >= -1e-9)
        else:
            inside = (e0 <= 1e-9) & (e1 <= 1e-9) & (e2 <= 1e-9)
        mask[r0 : r1 + 1, c0 : c1 + 1] |= inside
    return gx, gy, mask


def evaluate_folded_cloth_geometry(
    cloth_vertices_m: np.ndarray,
    cloth_faces: np.ndarray,
    template: ClothMeshTemplate,
    *,
    min_folded_iou: float = 0.80,
    min_area_coverage: float = 0.82,
    max_corner_mean_error_mm: float = 16.0,
    max_corner_worst_error_mm: float = 24.0,
    max_edge_symmetry_error_mm: float = 18.0,
    max_crease_straightness_mm: float = 12.0,
    max_layer_z_std_mm: float = 6.0,
    max_folded_height_mm: float = 22.0,
    max_normal_roughness: float = 0.12,
    grid_n: int = 72,
) -> dict[str, Any]:
    """Compute clean-room folded IoU/coverage, corner alignment, edge symmetry, and crease/layer flatness."""
    verts = np.asarray(cloth_vertices_m, dtype=np.float64)
    faces = np.asarray(cloth_faces, dtype=np.int64)
    expected_n = int(template.rest_world_xyz.shape[0])
    if verts.shape != (expected_n, 3) or not np.isfinite(verts).all():
        raise ValueError(f"Expected finite ({expected_n}, 3) cloth vertices, got {verts.shape}")

    spec = template.spec
    hx = 0.5 * float(spec.width_x_m)
    hy = 0.5 * float(spec.depth_y_m)

    # 1. Folded IoU & target half-rectangle area coverage in cloth-local coordinates.
    local_xy = spec.world_xy_to_local(verts[:, :2])
    pad = 0.045
    gx, gy, cloth_mask = _triangle_coverage_grid(
        local_xy,
        faces,
        (-hx - pad, hx + pad),
        (-hy - pad, hy + pad),
        grid_n=grid_n,
    )
    target_mask = (gx >= -hx) & (gx <= hx) & (gy >= 0.0) & (gy <= hy)
    inter_cnt = int(np.sum(cloth_mask & target_mask))
    union_cnt = int(np.sum(cloth_mask | target_mask))
    target_cnt = int(np.sum(target_mask))
    folded_iou = float(inter_cnt) / float(max(1, union_cnt))
    area_coverage = float(inter_cnt) / float(max(1, target_cnt))

    # 2. Corner-pair alignment error (checks BOTH vs initial far target AND vs current far corner).
    c_ids = template.corner_vertex_ids
    init_corners = spec.corner_positions_xy()
    nl_xy = verts[c_ids["near_left"], :2]
    nr_xy = verts[c_ids["near_right"], :2]
    fl_xy = verts[c_ids["far_left"], :2]
    fr_xy = verts[c_ids["far_right"], :2]

    err_left_target_mm = float(np.linalg.norm(nl_xy - init_corners["far_left"])) * 1000.0
    err_right_target_mm = float(np.linalg.norm(nr_xy - init_corners["far_right"])) * 1000.0
    err_left_pair_mm = float(np.linalg.norm(nl_xy - fl_xy)) * 1000.0
    err_right_pair_mm = float(np.linalg.norm(nr_xy - fr_xy)) * 1000.0

    left_corner_err_mm = max(err_left_target_mm, err_left_pair_mm)
    right_corner_err_mm = max(err_right_target_mm, err_right_pair_mm)
    corner_mean_err_mm = 0.5 * (left_corner_err_mm + right_corner_err_mm)
    corner_max_err_mm = max(left_corner_err_mm, right_corner_err_mm)

    # 3. Edge-symmetry error across full near-edge vs far-edge polyline + left-right asymmetry.
    near_pts = verts[list(template.near_edge_vertex_ids), :2]
    far_pts = verts[list(template.far_edge_vertex_ids), :2]
    edge_pair_dists_mm = np.linalg.norm(near_pts - far_pts, axis=1) * 1000.0
    edge_pair_rms_mm = float(np.sqrt(np.mean(edge_pair_dists_mm**2)))
    left_right_asymmetry_mm = abs(left_corner_err_mm - right_corner_err_mm)
    lateral_shift_mm = abs(
        float(np.mean(local_xy[list(template.near_edge_vertex_ids), 0]))
        - float(np.mean(local_xy[list(template.far_edge_vertex_ids), 0]))
    ) * 1000.0
    edge_symmetry_error_mm = max(edge_pair_rms_mm, left_right_asymmetry_mm, lateral_shift_mm)

    # 4. Crease line straightness & dual-layer flatness (Z spread, max height, normal flatness).
    crease_local_y = local_xy[list(template.crease_vertex_ids), 1]
    crease_straightness_mm = float(np.sqrt(np.mean(crease_local_y**2))) * 1000.0

    lower_z = verts[list(template.lower_half_vertex_ids), 2]
    upper_z = verts[list(template.upper_half_vertex_ids), 2]
    lower_z_std_mm = float(np.std(lower_z)) * 1000.0
    upper_z_std_mm = float(np.std(upper_z)) * 1000.0
    layer_flatness_z_std_mm = max(lower_z_std_mm, upper_z_std_mm)
    max_layer_z_mm = float(np.max(verts[:, 2])) * 1000.0

    # Normal out-of-plane roughness on non-crease interior faces (flat layers have |n_z| -> 1.0).
    tri_pts = verts[faces]
    tri_normals = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    tri_norms = np.linalg.norm(tri_normals, axis=1)
    rest_y_faces = template.rest_local_xy[faces, 1]
    non_crease_mask = (tri_norms > 1e-12) & (
        np.all(rest_y_faces >= -1e-9, axis=1) | np.all(rest_y_faces <= 1e-9, axis=1)
    )
    if np.any(non_crease_mask):
        abs_nz = np.abs(tri_normals[non_crease_mask, 2]) / tri_norms[non_crease_mask]
        layer_normal_roughness = float(np.mean(1.0 - np.clip(abs_nz, 0.0, 1.0)))
    else:
        layer_normal_roughness = 0.0

    failed_checks: list[str] = []
    if folded_iou < float(min_folded_iou):
        failed_checks.append("folded_iou")
    if area_coverage < float(min_area_coverage):
        failed_checks.append("area_coverage")
    if corner_mean_err_mm > float(max_corner_mean_error_mm) or corner_max_err_mm > float(max_corner_worst_error_mm):
        failed_checks.append("corner_alignment")
    if edge_symmetry_error_mm > float(max_edge_symmetry_error_mm):
        failed_checks.append("edge_symmetry")
    if (
        crease_straightness_mm > float(max_crease_straightness_mm)
        or layer_flatness_z_std_mm > float(max_layer_z_std_mm)
        or max_layer_z_mm > float(max_folded_height_mm)
        or layer_normal_roughness > float(max_normal_roughness)
    ):
        failed_checks.append("crease_layer_flatness")

    return {
        "passed": len(failed_checks) == 0,
        "failed_checks": tuple(failed_checks),
        "folded_iou": round(folded_iou, 4),
        "target_area_coverage": round(area_coverage, 4),
        "left_corner_error_mm": round(left_corner_err_mm, 3),
        "right_corner_error_mm": round(right_corner_err_mm, 3),
        "corner_pair_mean_error_mm": round(corner_mean_err_mm, 3),
        "corner_pair_max_error_mm": round(corner_max_err_mm, 3),
        "edge_pair_rms_mm": round(edge_pair_rms_mm, 3),
        "left_right_asymmetry_mm": round(left_right_asymmetry_mm, 3),
        "edge_symmetry_error_mm": round(edge_symmetry_error_mm, 3),
        "crease_straightness_mm": round(crease_straightness_mm, 3),
        "layer_flatness_z_std_mm": round(layer_flatness_z_std_mm, 3),
        "max_layer_z_mm": round(max_layer_z_mm, 3),
        "layer_normal_roughness": round(layer_normal_roughness, 5),
        "cpu_shape_evaluator_only_not_gpu_certified": True,
    }


@dataclass(frozen=True)
class BimanualClothEvalSpec:
    physics_dt: float = 1.0 / 60.0
    contact_N: float = 0.05
    min_pinch_span_m: float = BIMANUAL_CLOTH_MIN_PINCH_SPAN_M
    max_slack_ratio: float = BIMANUAL_CLOTH_DEFAULT_MAX_SLACK
    max_stretch_ratio: float = BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH
    dual_pinch_hold_s: float = 0.20
    tensioned_lift_hold_s: float = 0.25
    lift_min_z_m: float = 0.040
    max_single_arm_pinch_s: float = 0.15
    fold_settle_hold_s: float = 0.50
    retreat_hold_s: float = 1.0
    cloth_settle_vel_mps: float = 0.025
    min_folded_iou: float = 0.80
    min_area_coverage: float = 0.82
    max_corner_mean_error_mm: float = 16.0
    max_corner_worst_error_mm: float = 24.0
    max_edge_symmetry_error_mm: float = 18.0
    max_crease_straightness_mm: float = 12.0
    max_layer_z_std_mm: float = 6.0
    max_folded_height_mm: float = 22.0
    max_normal_roughness: float = 0.12
    home_tol_deg: float = STRICT_HOME_TOL_DEG
    effort_limit_Nm: float = STRICT_EFFORT_LIMIT_NM
    speed_limit_rad_s: float = STRICT_SPEED_LIMIT_RAD_S
    wrist_cam_clearance_m: float = STRICT_WRIST_CAM_CLEARANCE_M
    timeout_s: float = 120.0


class BimanualClothFoldTaskEvaluator:
    """Strict 60 Hz deformable cloth fold evaluator for ``bimanual_cloth_fold_v1``.

    Enforces ``require_measured_kinematics=True``, bilateral separated dual-arm pinch
    (>= 0.10 m, >= 0.05 N on disjoint corner vertex sets), continuous inter-pinch tension
    bounds, final folded shape metrics (IoU/coverage, corner-pair alignment, edge symmetry,
    crease/layer flatness), safety/torque/camera guards, release + home retreat dwell, and
    explicit physical pinch-clearance & deformable-solver HOLD flags.
    """

    def __init__(
        self,
        limits: Sequence[Sequence[float]] | np.ndarray,
        adjacent: Any,
        *,
        spec: BimanualClothEvalSpec = BimanualClothEvalSpec(),
        home_pose_preset: str = "folded_home_v1",
    ) -> None:
        self.limits = _normalize_limits_2x6x2(limits)
        self.adjacent = set(adjacent)
        self.spec = spec
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        self.home_q_2x5 = home_pose_q_2x6(self.home_pose_preset)[:, :5].copy()
        self.pinch_feasibility_hold = build_pinch_feasibility_hold()
        self.deformable_solver_hold = build_deformable_solver_hold()
        self.reset_state()

    def reset_state(self) -> None:
        self.reset_verified = False
        self.flags: dict[str, bool] = {
            "dual_separated_pinch_acquired": False,
            "tensioned_lift_and_fold": False,
            "continuous_tension_preserved": True,
            "released_folded_settled": False,
            "both_arms_home_settled": False,
        }
        self.dwell: dict[str, float] = {
            "dual_pinch": 0.0,
            "tensioned_lift": 0.0,
            "single_arm": 0.0,
            "fold_settle": 0.0,
            "bad_fold_settle": 0.0,
            "retreat": 0.0,
        }
        self.max_dwell_s: dict[str, float] = dict(self.dwell)
        self.failure: str | None = None
        self.start_t_s = 0.0
        self.last_t_s: float | None = None
        self.elapsed_s = 0.0
        self.max_speed = 0.0
        self.max_effort = 0.0
        self.min_wrist_cam_clearance_m = float("inf")
        self.max_tcp_tracking_mm = np.zeros(2, dtype=np.float64)
        self.collision_violations = 0
        self.template: ClothMeshTemplate | None = None
        self.rest_pinch_span_m: float | None = None
        self.last_vertices_m: np.ndarray | None = None
        self.min_active_pinch_span_m = float("inf")
        self.max_active_pinch_span_m = 0.0
        self.min_tension_ratio = float("inf")
        self.max_tension_ratio = 0.0
        self.min_slack_margin = float("inf")
        self.min_stretch_margin = float("inf")
        self.active_tension_samples = 0
        self.final_fold_metrics: dict[str, Any] | None = None
        self.reset_metrics: dict[str, Any] = {}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    @property
    def phase(self) -> str:
        if self.flags["both_arms_home_settled"]:
            return "cloth_fold_home_settled"
        if self.flags["released_folded_settled"]:
            return "cloth_fold_released_settled"
        if self.flags["tensioned_lift_and_fold"]:
            return "tensioned_fold_arc"
        if self.flags["dual_separated_pinch_acquired"]:
            return "dual_pinch_acquired"
        return "approach"

    @property
    def success(self) -> bool:
        return bool(self.reset_verified and self.failure is None and all(self.flags.values()))

    def reset(self, frame: DeformableClothFrame, template: ClothMeshTemplate) -> None:
        try:
            frame.validate(
                require_measured_kinematics=True,
                expected_num_vertices=int(template.rest_world_xyz.shape[0]),
                expected_num_faces=int(template.faces.shape[0]),
            )
            if float(frame.t_s) < 0.0:
                raise ValueError("negative_frame_timestamp")
        except ValueError as exc:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"BimanualClothFold reset prerequisite failed: {exc}") from exc

        anchors = template.spec.pinch_anchor_targets_xy()
        rest_span_m = float(anchors["rest_span_m"])
        if rest_span_m < self.spec.min_pinch_span_m:
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(
                f"Cloth template rest pinch span {rest_span_m:.4f} m < {self.spec.min_pinch_span_m:.3f} m"
            )

        verts = np.asarray(frame.cloth_vertices_m, dtype=np.float64)
        init_pos_err_m = float(np.max(np.linalg.norm(verts - template.rest_world_xyz, axis=1)))
        home_err_rad = float(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))
        max_pinch_n = float(np.max(frame.pinch_contact_forces_n))
        min_cam_clr_m = float(np.min(np.asarray(frame.wrist_cam_clearance_m, dtype=np.float64)))
        cloth_vel_max = (
            float(np.max(np.linalg.norm(frame.cloth_velocities_mps, axis=1)))
            if frame.cloth_velocities_mps is not None
            else 0.0
        )

        metrics = {
            "init_mesh_max_err_mm": round(init_pos_err_m * 1000.0, 3),
            "rest_pinch_span_m": round(rest_span_m, 5),
            "home_err_deg": round(float(np.degrees(home_err_rad)), 3),
            "max_pinch_force_n": round(max_pinch_n, 4),
            "table_contact_force_n": round(float(frame.table_contact_force_n), 4),
            "cloth_vel_max_mps": round(cloth_vel_max, 5),
            "min_wrist_cam_clearance_m": round(min_cam_clr_m, 5),
        }
        if (
            init_pos_err_m > 0.008
            or home_err_rad > np.deg2rad(1.0)
            or float(np.max(np.abs(frame.qd))) > 0.025
            or cloth_vel_max > 0.025
            or max_pinch_n >= self.spec.contact_N
            or float(frame.table_contact_force_n) < self.spec.contact_N
            or min_cam_clr_m < self.spec.wrist_cam_clearance_m
        ):
            self.reset_verified = False
            self._fail("invalid_reset")
            raise RuntimeError(f"BimanualClothFold reset check failed: {metrics}")

        self.reset_state()
        self.template = template
        self.rest_pinch_span_m = rest_span_m
        self.reset_metrics = metrics
        self.start_t_s = float(frame.t_s)
        self.last_t_s = float(frame.t_s)
        self.last_vertices_m = verts.copy()
        self.min_wrist_cam_clearance_m = min_cam_clr_m
        self.reset_verified = True

    def _audit_contacts(self, contacts: Sequence[tuple[str, str, float]]) -> bool:
        for src, dst, force in contacts:
            if float(force) < self.spec.contact_N or src == dst:
                continue
            if "/" not in src and "/" not in dst:
                if frozenset((src, dst)) == frozenset((BIMANUAL_CLOTH_PRIM_NAME, "Table")):
                    continue
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{src}:{dst}")
                return False
            if "/" not in src and "/" in dst:
                src, dst = dst, src
            side, body = src.split("/", 1)
            allowed = dst == "Table" and body == "base"
            if "/" in dst:
                other_side, other_body = dst.split("/", 1)
                allowed |= side == other_side and frozenset((body, other_body)) in self.adjacent
            if dst == BIMANUAL_CLOTH_PRIM_NAME and side in ("left", "right") and body in ("gripper", "jaw"):
                allowed = True
            if not allowed:
                self.collision_violations += 1
                self._fail(f"forbidden_contact:{src}:{dst}")
                return False
        return True

    def update(self, frame: DeformableClothFrame) -> None:
        if self.failure is not None:
            return
        if not self.reset_verified or self.template is None or self.rest_pinch_span_m is None or self.last_t_s is None:
            self._fail("reset_required")
            return
        try:
            frame.validate(
                require_measured_kinematics=True,
                expected_num_vertices=int(self.template.rest_world_xyz.shape[0]),
                expected_num_faces=int(self.template.faces.shape[0]),
            )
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

        # Wrist-camera clearance, actuator, joint-limit, and contact safety guards.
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
        if not self._audit_contacts(frame.contacts):
            return

        verts = np.asarray(frame.cloth_vertices_m, dtype=np.float64)
        if float(np.min(verts[:, 2])) < -0.02:
            self._fail("cloth_fell_off_table")
            return
        if frame.cloth_velocities_mps is not None:
            cloth_vel_max = float(np.max(np.linalg.norm(frame.cloth_velocities_mps, axis=1)))
        elif self.last_vertices_m is not None:
            cloth_vel_max = float(np.max(np.linalg.norm(verts - self.last_vertices_m, axis=1))) / dt
        else:
            cloth_vel_max = 0.0
        self.last_vertices_m = verts.copy()

        # Per-arm bilateral pinch contact verification (>= 0.05 N on BOTH fixed finger & moving jaw).
        pf = np.asarray(frame.pinch_contact_forces_n, dtype=np.float64)
        left_bilateral = float(np.min(pf[0])) >= self.spec.contact_N
        right_bilateral = float(np.min(pf[1])) >= self.spec.contact_N
        left_any = float(np.max(pf[0])) >= self.spec.contact_N
        right_any = float(np.max(pf[1])) >= self.spec.contact_N
        no_pinch_contact = (not left_any) and (not right_any)

        left_vids = set(int(v) for v in frame.pinch_vertex_indices[0])
        right_vids = set(int(v) for v in frame.pinch_vertex_indices[1])
        anchors = np.asarray(frame.pinch_anchors_m, dtype=np.float64)
        pinch_span_m = float(np.linalg.norm(anchors[1] - anchors[0]))

        # Single-arm pinch guard: reject prolonged unilateral pinching or lifting without both arms.
        one_arm_only = left_any ^ right_any
        if one_arm_only:
            active_anchor_z = float(anchors[0, 2] if left_any else anchors[1, 2])
            self.dwell["single_arm"] += dt
            self.max_dwell_s["single_arm"] = max(self.max_dwell_s["single_arm"], self.dwell["single_arm"])
            if active_anchor_z >= self.spec.lift_min_z_m or self.dwell["single_arm"] > self.spec.max_single_arm_pinch_s:
                self._fail("single_arm_pinch_rejected")
                return
        else:
            self.dwell["single_arm"] = 0.0

        # Dual bilateral pinch verification & continuous inter-pinch tension check.
        dual_bilateral_now = left_bilateral and right_bilateral
        if dual_bilateral_now:
            if not left_vids or not right_vids:
                self._fail("missing_pinch_vertex_sets")
                return
            if left_vids & right_vids:
                self._fail("overlapping_pinch_vertex_sets")
                return
            if pinch_span_m < self.spec.min_pinch_span_m - 1e-9:
                self.flags["continuous_tension_preserved"] = False
                self._fail("pinch_separation_below_min")
                return

            tension_ratio = pinch_span_m / float(self.rest_pinch_span_m)
            min_ratio = 1.0 - float(self.spec.max_slack_ratio)
            max_ratio = 1.0 + float(self.spec.max_stretch_ratio)
            slack_margin = tension_ratio - min_ratio
            stretch_margin = max_ratio - tension_ratio

            self.active_tension_samples += 1
            self.min_active_pinch_span_m = min(self.min_active_pinch_span_m, pinch_span_m)
            self.max_active_pinch_span_m = max(self.max_active_pinch_span_m, pinch_span_m)
            self.min_tension_ratio = min(self.min_tension_ratio, tension_ratio)
            self.max_tension_ratio = max(self.max_tension_ratio, tension_ratio)
            self.min_slack_margin = min(self.min_slack_margin, slack_margin)
            self.min_stretch_margin = min(self.min_stretch_margin, stretch_margin)

            if tension_ratio < min_ratio - 1e-9:
                self.flags["continuous_tension_preserved"] = False
                self._fail(f"excessive_cloth_slack:{tension_ratio:.4f}<{min_ratio:.4f}")
                return
            if tension_ratio > max_ratio + 1e-9:
                self.flags["continuous_tension_preserved"] = False
                self._fail(f"excessive_cloth_stretch_tear:{tension_ratio:.4f}>{max_ratio:.4f}")
                return

            self.dwell["dual_pinch"] += dt
            self.max_dwell_s["dual_pinch"] = max(self.max_dwell_s["dual_pinch"], self.dwell["dual_pinch"])
            if self.dwell["dual_pinch"] + 1e-9 >= self.spec.dual_pinch_hold_s:
                self.flags["dual_separated_pinch_acquired"] = True

            lifted_both = (
                self.flags["dual_separated_pinch_acquired"]
                and float(min(anchors[0, 2], anchors[1, 2])) >= self.spec.lift_min_z_m
            )
            self.dwell["tensioned_lift"] = self.dwell["tensioned_lift"] + dt if lifted_both else 0.0
            self.max_dwell_s["tensioned_lift"] = max(
                self.max_dwell_s["tensioned_lift"], self.dwell["tensioned_lift"]
            )
            if self.dwell["tensioned_lift"] + 1e-9 >= self.spec.tensioned_lift_hold_s:
                self.flags["tensioned_lift_and_fold"] = True
        else:
            self.dwell["dual_pinch"] = 0.0
            self.dwell["tensioned_lift"] = 0.0

        # Post-release cloth geometry & settle verification.
        cloth_resting = (
            self.flags["tensioned_lift_and_fold"]
            and no_pinch_contact
            and float(frame.table_contact_force_n) >= self.spec.contact_N
            and cloth_vel_max <= self.spec.cloth_settle_vel_mps
        )
        fold_ok_now = False
        if cloth_resting:
            fold_eval = evaluate_folded_cloth_geometry(
                verts,
                frame.cloth_faces,
                self.template,
                min_folded_iou=self.spec.min_folded_iou,
                min_area_coverage=self.spec.min_area_coverage,
                max_corner_mean_error_mm=self.spec.max_corner_mean_error_mm,
                max_corner_worst_error_mm=self.spec.max_corner_worst_error_mm,
                max_edge_symmetry_error_mm=self.spec.max_edge_symmetry_error_mm,
                max_crease_straightness_mm=self.spec.max_crease_straightness_mm,
                max_layer_z_std_mm=self.spec.max_layer_z_std_mm,
                max_folded_height_mm=self.spec.max_folded_height_mm,
                max_normal_roughness=self.spec.max_normal_roughness,
            )
            self.final_fold_metrics = fold_eval
            fold_ok_now = bool(fold_eval["passed"])
            if not fold_ok_now:
                self.dwell["bad_fold_settle"] += dt
                self.max_dwell_s["bad_fold_settle"] = max(
                    self.max_dwell_s["bad_fold_settle"], self.dwell["bad_fold_settle"]
                )
                if self.dwell["bad_fold_settle"] + 1e-9 >= self.spec.fold_settle_hold_s:
                    failed_str = ",".join(fold_eval["failed_checks"]) or "geometry"
                    self._fail(f"fold_quality_rejected:{failed_str}")
                    return
            else:
                self.dwell["bad_fold_settle"] = 0.0
        else:
            self.dwell["bad_fold_settle"] = 0.0

        self.dwell["fold_settle"] = self.dwell["fold_settle"] + dt if fold_ok_now else 0.0
        self.max_dwell_s["fold_settle"] = max(self.max_dwell_s["fold_settle"], self.dwell["fold_settle"])
        if self.dwell["fold_settle"] + 1e-9 >= self.spec.fold_settle_hold_s:
            self.flags["released_folded_settled"] = True

        arms_home = float(np.degrees(np.max(np.abs(frame.q[:, :5] - self.home_q_2x5)))) < self.spec.home_tol_deg
        retreat_now = self.flags["released_folded_settled"] and fold_ok_now and arms_home
        self.dwell["retreat"] = self.dwell["retreat"] + dt if retreat_now else 0.0
        self.max_dwell_s["retreat"] = max(self.max_dwell_s["retreat"], self.dwell["retreat"])
        if self.dwell["retreat"] + 1e-9 >= self.spec.retreat_hold_s:
            self.flags["both_arms_home_settled"] = True

        if self.elapsed_s >= self.spec.timeout_s and not self.success:
            self._fail("timeout")

    def summary(self) -> dict[str, Any]:
        return {
            "reset_verified": bool(self.reset_verified),
            "success": bool(self.success),
            "failure": self.failure,
            "terminal_phase": self.phase,
            "flags": dict(self.flags),
            "elapsed_s": round(float(self.elapsed_s), 4),
            "rest_pinch_span_m": (
                round(float(self.rest_pinch_span_m), 5) if self.rest_pinch_span_m is not None else None
            ),
            "active_tension_samples": int(self.active_tension_samples),
            "min_active_pinch_span_m": (
                round(float(self.min_active_pinch_span_m), 5)
                if np.isfinite(self.min_active_pinch_span_m)
                else None
            ),
            "max_active_pinch_span_m": (
                round(float(self.max_active_pinch_span_m), 5)
                if self.active_tension_samples > 0
                else None
            ),
            "min_tension_ratio": (
                round(float(self.min_tension_ratio), 5) if np.isfinite(self.min_tension_ratio) else None
            ),
            "max_tension_ratio": (
                round(float(self.max_tension_ratio), 5) if self.active_tension_samples > 0 else None
            ),
            "min_slack_margin": (
                round(float(self.min_slack_margin), 5) if np.isfinite(self.min_slack_margin) else None
            ),
            "min_stretch_margin": (
                round(float(self.min_stretch_margin), 5) if np.isfinite(self.min_stretch_margin) else None
            ),
            "max_dual_pinch_dwell_s": round(float(self.max_dwell_s["dual_pinch"]), 4),
            "max_tensioned_lift_dwell_s": round(float(self.max_dwell_s["tensioned_lift"]), 4),
            "max_fold_settle_dwell_s": round(float(self.max_dwell_s["fold_settle"]), 4),
            "max_retreat_dwell_s": round(float(self.max_dwell_s["retreat"]), 4),
            "final_fold_metrics": dict(self.final_fold_metrics) if self.final_fold_metrics is not None else None,
            "min_wrist_cam_clearance_m": (
                round(float(self.min_wrist_cam_clearance_m), 5)
                if np.isfinite(self.min_wrist_cam_clearance_m)
                else None
            ),
            "camera_clearance_verified": bool(
                np.isfinite(self.min_wrist_cam_clearance_m)
                and self.min_wrist_cam_clearance_m >= self.spec.wrist_cam_clearance_m
            ),
            "max_speed_rad_s": round(float(self.max_speed), 5),
            "max_effort_nm": round(float(self.max_effort), 5),
            "max_tcp_tracking_mm": self.max_tcp_tracking_mm.tolist(),
            "collision_violations": int(self.collision_violations),
            "qualification_status": "unqualified",
            "gpu_physics_qualified": False,
            "gpu_render_qualified": False,
            "sim2real_qualified": False,
            "pinch_feasibility_hold": dict(self.pinch_feasibility_hold),
            "deformable_solver_hold": dict(self.deformable_solver_hold),
            "ownership_and_license": dict(BIMANUAL_CLOTH_OWNERSHIP_METADATA),
        }


__all__ = [
    "BimanualClothEvalSpec",
    "BimanualClothFoldTaskEvaluator",
    "DeformableClothFrame",
    "evaluate_folded_cloth_geometry",
]
