"""Pure-CPU OpenUSD derivation helpers for locally provided SO-101 assets.

Zero proprietary NVIDIA assets are bundled in this repository. These helpers operate
strictly on user-provided, license-accepted inputs:

- Stage A (``compose_camera_usd``): combines user-provided standard SO-101 USD physics
  with the authored wrist camera housing and pinhole optical leaf from the user's
  SysID USD, asserting exact prim-level physics signature preservation.
- Stage B (external prerequisite): capturing the 197 native PhysX cooked convex hulls
  requires legacy Isaac Sim 6.2 Kit (``omni.physx.get_physx_cooking_interface()``),
  which is NOT exposed in kit-less Isaac Lab 3.1 ``ovphysx``. Users must supply either
  that readback manifest bundle or an already-qualified geometry-only USD.
- Stage C (``bake_cooked_hulls_usd``): validates closed outward manifold hulls and bakes
  them into a geometry-only USD with ``physics:approximation = "convexHull"``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _geom_hash(prim: Any) -> str:
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    h = hashlib.sha256()
    for attr in (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr()):
        h.update(np.asarray(attr.Get()).tobytes())
    return h.hexdigest()


def validate_cooked_hull(hull: Mapping[str, Any]) -> tuple[float, int]:
    """Validate one cooked convex hull for finiteness, closed manifold edges, and outward normals.

    Returns ``(max_plane_residual_m, unique_edge_count)``.
    Raises ``ValueError`` on open edges, inverted face normals, non-finite vertices,
    duplicate face indices, or out-of-range indices.
    """
    verts = np.asarray(hull["vertices"], dtype=np.float64)
    inds = [int(i) for i in hull["indices"]]
    polys = hull["polygons"]
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4 or not np.isfinite(verts).all():
        raise ValueError(f"Invalid hull vertex array shape/values: {verts.shape}")
    if not inds or min(inds) < 0 or max(inds) >= len(verts):
        raise ValueError("Hull indices are empty or out of vertex bounds")
    if not polys:
        raise ValueError("Hull contains no polygons")

    edges: Counter[tuple[int, int]] = Counter()
    max_residual = 0.0
    for poly in polys:
        base = int(poly["index_base"])
        num_v = int(poly["num_vertices"])
        if num_v < 3 or base < 0 or base + num_v > len(inds):
            raise ValueError(f"Invalid polygon slice base={base}, num_vertices={num_v}")
        ids = inds[base : base + num_v]
        if len(set(ids)) != num_v:
            raise ValueError(f"Polygon contains duplicate vertex indices: {ids}")
        for i, j in zip(ids, ids[1:] + ids[:1], strict=True):
            edges[(i, j) if i < j else (j, i)] += 1
        face = verts[ids]
        plane = np.asarray(poly["plane"], dtype=np.float64)
        if plane.shape != (4,) or not np.isfinite(plane).all():
            raise ValueError(f"Invalid polygon plane: {plane!r}")
        max_residual = max(max_residual, float(np.abs(face @ plane[:3] + plane[3]).max()))
        normal_cross = np.cross(face[1] - face[0], face[2] - face[0])
        if float(np.dot(normal_cross, plane[:3])) <= 0.0:
            raise ValueError("Polygon winding is not outward relative to plane normal")

    if not all(count == 2 for count in edges.values()):
        open_edges = sum(1 for count in edges.values() if count != 2)
        raise ValueError(f"Hull is not a closed 2-manifold ({open_edges} non-manifold edges)")
    return max_residual, len(edges)


def physics_signature(stage: Any) -> dict[str, Any]:
    """Extract prim-level physics/drive/collision schema signature for invariance assertions."""
    from pxr import Usd

    result: dict[str, Any] = {}
    root = stage.GetDefaultPrim()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        attrs = {
            a.GetName(): str(a.Get())
            for a in prim.GetAttributes()
            if a.GetName().startswith(("physics:", "physx", "drive:", "mjc:"))
        }
        rels = {
            r.GetName(): [str(t) for t in r.GetTargets()]
            for r in prim.GetRelationships()
            if r.GetName().startswith("physics:")
        }
        schemas = [
            s
            for s in prim.GetAppliedSchemas()
            if any(tok in s.lower() for tok in ("physics", "physx", "collision", "rigid", "mass", "drive"))
        ]
        if attrs or rels or schemas:
            result[str(prim.GetPath())] = {"attributes": attrs, "relationships": rels, "schemas": schemas}
    return result


def compose_camera_usd(
    standard_usd: str | Path,
    sysid_usd: str | Path,
    output_usda: str | Path,
) -> dict[str, Any]:
    """Stage A (CPU): compose standard SO-101 physics + authored SysID wrist camera housing/pinhole.

    Refuses overwrite of ``output_usda``, sibling ``_source.usda``, or sibling ``.json`` report.
    Asserts ``physics_signature(stage) == physics_signature(baseline)`` before saving report.
    """
    from pxr import Usd, UsdGeom, UsdShade

    standard = Path(standard_usd).expanduser().resolve()
    sysid = Path(sysid_usd).expanduser().resolve()
    output = Path(output_usda).expanduser().resolve()
    view_path = output.with_name(output.stem + "_source.usda")
    report_path = output.with_suffix(".json")

    if output.exists() or report_path.exists() or view_path.exists():
        raise FileExistsError(f"Fresh camera composition paths required; existing output near {output}")
    if not standard.is_file() or not sysid.is_file():
        raise FileNotFoundError("Both --standard-usd and --sysid-usd must exist locally")

    baseline = Usd.Stage.Open(str(standard))
    source = Usd.Stage.Open(str(sysid))
    if baseline is None or source is None:
        raise ValueError("Failed to open standard or SysID USD stage")

    for stage, variants in (
        (baseline, {"Physics": "PhysX", "Robot": "Robot", "Sensor": "None"}),
        (source, {"Physics": "physx", "Robot": "robot", "Sensor": "sensors"}),
    ):
        for name, value in variants.items():
            vset = stage.GetDefaultPrim().GetVariantSet(name)
            if value not in vset.GetVariantNames():
                raise ValueError(f"Unsupported USD variant {name}={value}")
            vset.SetVariantSelection(value)

    root = source.GetDefaultPrim().GetPath()
    base_root = baseline.GetDefaultPrim().GetPath()
    camera = UsdGeom.Camera(source.GetPrimAtPath(root.AppendPath("gripper/wowrobo_2MP_camera")))
    housing = source.GetPrimAtPath(root.AppendPath("gripper/visuals/camera_mount"))
    if not camera or not housing:
        raise ValueError("SysID camera prim or physical housing prim absent; refusing approximation")

    output.parent.mkdir(parents=True, exist_ok=True)
    view = Usd.Stage.CreateNew(str(view_path))
    selected = view.DefinePrim(root, "Xform")
    view.SetDefaultPrim(selected)
    selected.GetReferences().AddReference(str(sysid))
    for n, v in {"Physics": "physx", "Robot": "robot", "Sensor": "sensors"}.items():
        selected.GetVariantSet(n).SetVariantSelection(v)
    view.GetRootLayer().Save()

    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    robot = stage.DefinePrim(base_root, "Xform")
    stage.SetDefaultPrim(robot)
    robot.GetReferences().AddReference(str(standard))
    for n, v in {"Physics": "PhysX", "Robot": "Robot", "Sensor": "None"}.items():
        robot.GetVariantSet(n).SetVariantSelection(v)

    target = base_root.AppendPath("gripper/visuals/camera_mount")
    if baseline.GetPrimAtPath(target):
        raise ValueError("Baseline already defines camera housing; review before composition")
    stage.OverridePrim(base_root.AppendPath("gripper/visuals")).SetInstanceable(False)
    stage.DefinePrim(target).GetReferences().AddReference(str(view_path), housing.GetPath())

    looks = base_root.AppendPath("CameraLooks")
    stage.DefinePrim(looks, "Scope").GetReferences().AddReference(str(view_path), root.AppendPath("Looks"))
    for prim in Usd.PrimRange(housing, Usd.TraverseInstanceProxies()):
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            continue
        rel = material.GetPath().MakeRelativePath(root.AppendPath("Looks"))
        if str(rel).startswith(".."):
            raise ValueError("Camera material escaped authored Looks scope")
        dest = stage.GetPrimAtPath(target.AppendPath(prim.GetPath().MakeRelativePath(housing.GetPath())))
        while dest.IsInstanceProxy():
            dest = dest.GetParent()
        UsdShade.MaterialBindingAPI.Apply(dest).Bind(UsdShade.Material(stage.GetPrimAtPath(looks.AppendPath(rel))))

    native = base_root.AppendPath("gripper/wowrobo_2MP_camera")
    parent = stage.DefinePrim(native, "Camera")
    parent.GetReferences().AddReference(str(view_path), camera.GetPath())
    pinhole = UsdGeom.Camera.Define(stage, native.AppendChild("pinhole"))
    for attr in camera.GetPrim().GetAttributes():
        if attr.GetName().startswith("xformOp") or attr.GetName() == "xformOpOrder":
            continue
        value = attr.Get()
        if value is not None:
            pinhole.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=attr.IsCustom()).Set(value)

    if physics_signature(stage) != physics_signature(baseline):
        raise ValueError("Camera composition altered baseline physics signature; refused")
    stage.GetRootLayer().Save()

    matrix = np.asarray(UsdGeom.XformCache().GetLocalTransformation(parent)[0]).T
    authored_scale = np.linalg.norm(matrix[:3, :3], axis=0)
    if np.any(authored_scale <= 0):
        raise ValueError("Degenerate authored camera transform")
    matrix[:3, :3] /= authored_scale
    cam_geom = UsdGeom.Camera(pinhole)
    fx = 640.0 * cam_geom.GetFocalLengthAttr().Get() / cam_geom.GetHorizontalApertureAttr().Get()
    report = {
        "schema_version": 1,
        "profile": "robotstudio_camera",
        "camera_relative_path": "gripper/wowrobo_2MP_camera/pinhole",
        "output_usda": str(output),
        "source_view_usda": str(view_path),
        "native_resolution_wh": [640, 480],
        "intrinsic_3x3": [[fx, 0.0, 320.0], [0.0, fx, 240.0], [0.0, 0.0, 1.0]],
        "authored_gripper_to_camera_ros": (matrix @ np.diag([1.0, -1.0, -1.0, 1.0])).tolist(),
        "focal_length_mm": float(cam_geom.GetFocalLengthAttr().Get()),
        "horizontal_aperture_mm": float(cam_geom.GetHorizontalApertureAttr().Get()),
        "vertical_aperture_mm": float(cam_geom.GetVerticalApertureAttr().Get()),
        "benchmark_physics_unchanged": True,
        "housing_collision_or_inertia_added": False,
        "sha256": {
            "standard_usd": _sha256_file(standard),
            "sysid_usd": _sha256_file(sysid),
            "output_usda": _sha256_file(output),
            "source_view_usda": _sha256_file(view_path),
        },
    }
    with report_path.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    return report


def bake_cooked_hulls_usd(
    base_usd: str | Path,
    hulls_manifest_json: str | Path,
    output_usd: str | Path,
    *,
    expected_hull_count: int | None = 197,
    root_prim_path: str = "/so101_new_calib",
) -> dict[str, Any]:
    """Stage C (CPU): bake validated native PhysX convex hulls into a geometry-only USD.

    Reads a user-supplied readback ``manifest.json`` (produced by legacy Isaac Sim 6.2 Kit
    ``omni.physx.get_physx_cooking_interface()``) and verifies per-collider SHA-256 digests
    plus closed-manifold/outward-normal invariants via :func:`validate_cooked_hull`.
    Refuses to overwrite an existing ``output_usd`` or ``<output>.audit.json``.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    base_path = Path(base_usd).expanduser().resolve()
    manifest_path = Path(hulls_manifest_json).expanduser().resolve()
    out_path = Path(output_usd).expanduser().resolve()
    audit_path = out_path.with_name(out_path.name + ".audit.json")

    if out_path.exists() or audit_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output/audit at {out_path}")
    if not base_path.is_file():
        raise FileNotFoundError(f"Base USD not found: {base_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cooked hulls manifest not found: {manifest_path}")

    raw_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hull_entries = manifest.get("hulls")
    if not isinstance(hull_entries, list) or not hull_entries:
        raise ValueError("Hulls manifest must contain a non-empty 'hulls' list")

    base_stage = Usd.Stage.Open(str(base_path))
    if base_stage is None:
        raise ValueError(f"Cannot open base USD stage: {base_path}")
    source_snapshot_layer = base_stage.Flatten(addSourceFileComment=False)
    dest_layer = Sdf.Layer.CreateAnonymous("bake_cooked_hulls_dest.usda")
    dest_layer.TransferContent(source_snapshot_layer)
    stage = Usd.Stage.Open(dest_layer)
    root_layer = stage.GetRootLayer()

    by_body: Counter[str] = Counter()
    total_hulls = 0
    total_edges = 0
    max_plane_err = 0.0
    collider_summaries: list[dict[str, Any]] = []

    for entry in hull_entries:
        src_path = str(entry["path"])
        if "/Left_Robot/" in src_path:
            local_path = src_path.replace("/World/envs/env_0/Left_Robot", root_prim_path)
        elif src_path.startswith(root_prim_path + "/"):
            local_path = src_path
        else:
            local_path = src_path

        original = base_stage.GetPrimAtPath(local_path)
        if not original or not original.IsValid():
            raise ValueError(f"Collider prim not found in base USD: {local_path}")
        if source_snapshot_layer.GetPrimAtPath(Sdf.Path(local_path)) is None:
            raise ValueError(f"Composed collider spec missing in flattened source snapshot: {local_path}")
        if "source_mesh_sha256" in entry and entry["source_mesh_sha256"] is not None:
            actual_mesh_sha = _geom_hash(original)
            if actual_mesh_sha != str(entry["source_mesh_sha256"]):
                raise ValueError(f"Source mesh SHA mismatch for {local_path}")

        hull_file = (raw_dir / str(entry["raw_hull_file"])).resolve()
        if not hull_file.is_file():
            raise FileNotFoundError(f"Missing cooked hull JSON: {hull_file}")
        if "raw_hull_sha256" in entry and entry["raw_hull_sha256"] is not None:
            if _sha256_file(hull_file) != str(entry["raw_hull_sha256"]):
                raise ValueError(f"Cooked hull JSON SHA mismatch: {hull_file}")

        hulls = json.loads(hull_file.read_text(encoding="utf-8"))
        if "cooked_hull_count" in entry and len(hulls) != int(entry["cooked_hull_count"]):
            raise ValueError(f"Hull count mismatch for {local_path}: {len(hulls)} != {entry['cooked_hull_count']}")

        for idx, hull in enumerate(hulls):
            residual, n_edges = validate_cooked_hull(hull)
            max_plane_err = max(max_plane_err, residual)
            total_edges += n_edges
            dest_path = local_path if idx == 0 else f"{local_path}_physx_native_{idx:03d}"
            if idx > 0:
                if not Sdf.CopySpec(source_snapshot_layer, Sdf.Path(local_path), root_layer, Sdf.Path(dest_path)):
                    raise RuntimeError(f"Sdf.CopySpec failed from flattened source snapshot: {local_path} -> {dest_path}")
            prim = stage.GetPrimAtPath(dest_path)
            mesh = UsdGeom.Mesh(prim)
            verts_f32 = np.asarray(hull["vertices"], dtype=np.float32)
            counts = [int(f["num_vertices"]) for f in hull["polygons"]]
            indices = [
                int(n)
                for f in hull["polygons"]
                for n in hull["indices"][int(f["index_base"]) : int(f["index_base"]) + int(f["num_vertices"])]
            ]
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts_f32))
            mesh.GetFaceVertexCountsAttr().Set(counts)
            mesh.GetFaceVertexIndicesAttr().Set(indices)
            mesh.GetExtentAttr().Set([Gf.Vec3f(*verts_f32.min(0).tolist()), Gf.Vec3f(*verts_f32.max(0).tolist())])
            mesh.GetSubdivisionSchemeAttr().Set("none")
            for attr in list(prim.GetAttributes()):
                if attr.GetName().startswith("primvars:") or attr.GetName() == "normals":
                    prim.RemoveProperty(attr.GetName())
            approx = prim.GetAttribute("physics:approximation")
            if not approx:
                approx = prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token)
            approx.Set("convexHull")
            total_hulls += 1

        body_name = str(entry.get("body", "unknown"))
        by_body[body_name] += len(hulls)
        collider_summaries.append({"source_path": local_path, "body": body_name, "hull_count": len(hulls)})

    if expected_hull_count is not None and total_hulls != int(expected_hull_count):
        raise ValueError(f"Expected {expected_hull_count} cooked hulls, baked {total_hulls}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(out_path))
    report = {
        "schema_version": "robot_usd_hull_bake_audit_v1",
        "status": "STATIC_BAKED_GEOMETRY_ONLY_NOT_SOLVER_PARITY",
        "base_usd_sha256": _sha256_file(base_path),
        "hulls_manifest_sha256": _sha256_file(manifest_path),
        "output_usd_sha256": _sha256_file(out_path),
        "total_hulls": total_hulls,
        "per_body_hull_counts": dict(by_body),
        "max_plane_residual_m": max_plane_err,
        "total_closed_edge_pairs": total_edges,
        "colliders": collider_summaries,
        "note": "Geometry-only CPU bake; no material, actuator, or solver parameters modified.",
    }
    with audit_path.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    return report


__all__ = [
    "bake_cooked_hulls_usd",
    "compose_camera_usd",
    "physics_signature",
    "validate_cooked_hull",
]
