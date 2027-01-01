"""Canonical dual-asset contract binding physical cooked hulls and authored analytical USD.

Authored analytical triangles are NEVER substituted for cooked physics hulls, and cooked
physics hulls (which contain n-gons) are NEVER passed into ``SO101Model``. Zero defaults,
zero sibling-repo fallbacks, zero downloads, zero copying or modification of local assets.
The known canonical lineage is deliberately exact; any recomposed asset requires separate
qualification and explicit approval.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

PHYSICAL_SHA: str = "0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9"
ANALYTICAL_SHA: str = "00b495bae428252d4683036117e0f551f46e82d197bd16755ea90b9547d6b6a3"
CAMERA_SOURCE_SHA: str = "62320a752a4abcff1e95759a5cc7299b52a66d8230bf8a1766be8b276bbba2d4"
MANIFEST_SHA: str = "01a2d0f0bf552e93f1dbbcad39bd7084b7d9bcb884ea4894dd1a73579998819c"
PORTABLE_ANALYTICAL_SHA: str = "7b87484c1fb307fc19beffbd3b8e61cb997c6fba12e6bac99d36b01fdeff386b"
PORTABLE_CAMERA_SOURCE_SHA: str = "a36fbfe73a34d9db423c625eb905a380dfccd8ea51aee9cc50431fa722cc76a8"
PORTABLE_MANIFEST_SCHEMA: str = "canonical_portable_analytical_manifest_v1"
PINNED_PORTABLE_MANIFEST_SHA256: str = "046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69"
CANONICAL_TCP_POSITION_GRIPPER_M: tuple[float, float, float] = (0.014100000381469786, 0.0, -0.09)
SCHEMA: str = "canonical_dual_asset_contract_v1"

# Closed-set canonical root-relative POSIX dependency hashes (metadata/hashes only; zero asset bytes).
CANONICAL_UNDERLYING_19_REL_SHA256: dict[str, str] = {
    "standard/configuration/so101_new_calib_base.usd": "cb686d1fb3f1a7b44b7f343214eae4cce49687e7900e2b7ff1545ee7190284e3",
    "standard/configuration/so101_new_calib_physics.usd": "51215765a73c4f41845631aa716b6c11e27c83a24499e77f5b2756375748668f",
    "standard/configuration/so101_new_calib_robot.usd": "19414f5b9b6590665ebc07cf8a84ebd0279a5501636c56ff8ee83467a6d87367",
    "standard/so101_new_calib.usd": "04ef30434ff8bb752241ce5c6d33304ad04629b5d9290c580c4fd8b9fc89efb3",
    "sysid_camera/payloads/Physics/physics.usda": "859dfddc29fd5e4c0ec753f6842d87d26d3fcd381f5efa9722d68a4789a3ae27",
    "sysid_camera/payloads/Physics/physx.usda": "478fc4568b13906897027c683a11c382fd0b1d81f9d79229fbd35956b00cd1af",
    "sysid_camera/payloads/Robot/robot.usda": "a3fd163e24ad42fa534085b089f7f579b29254c709a043e0f68c8bf8aea704d4",
    "sysid_camera/payloads/Sensor/sensors.usda": "be447310348d89308a09706dfa6b61540e441e85095d65c0b39f8cc4f3e03f93",
    "sysid_camera/payloads/base.usda": "f7125f84967821eb2540a3b6d5674f2681be722dec2f5343ba5718d474412205",
    "sysid_camera/payloads/geometries.usd": "2fb01028b0866a3f3f9c38fa3d56eb9ba174a93810ab460621a4e639aa7cafec",
    "sysid_camera/payloads/instances.usda": "bd026f2b4cb445c2eeee8acbb489886484e0928aaca006b1520140c84b3e159c",
    "sysid_camera/payloads/materials.usda": "92a576efc9e6f642b23c3fb44c1dc71fe578f1141bb8a5980de91bc6d34f7f09",
    "sysid_camera/payloads/robot.usda": "3fcc5e3444b6ef1e2c11a36cf5d2cdc26dd577246aaf11e327cefae02399192b",
    "sysid_camera/payloads/so101-camera_mount/SO-101_camera_mount.usda": "e5f5acbf93fce4ffad87ceefcc982a0b9552060ff46c6e07ca67ca27b65617a2",
    "sysid_camera/payloads/so101-camera_mount/payloads/base.usda": "678c619c6125b587747bf570741bfcb8968dcfebda15a0e1405162ecd85fe73b",
    "sysid_camera/payloads/so101-camera_mount/payloads/geometries.usd": "ac913f1be2c235ae27214a5d6f6008f206491d31c6e844f937da5ec27fe3b653",
    "sysid_camera/payloads/so101-camera_mount/payloads/instances.usda": "f625094f7a97e2d971ddef19ca4dbea0d0eb86ef2ef9648ec50cd3bb203c34a3",
    "sysid_camera/payloads/so101-camera_mount/payloads/materials.usda": "19b6e7dc1331d76ccec313ae6f17d53acb64f74e9bcd7bde2180c5e03f615ac8",
    "sysid_camera/so101_new_calib.usda": "d4067639489ecc99f7da2637de72098fd6155a2d54f32a8a49afe412a291612c",
}
CANONICAL_ORIGINAL_REL_SHA256: dict[str, str] = {
    "camera_equipped/robotstudio_camera.usda": ANALYTICAL_SHA,
    "camera_equipped/robotstudio_camera_source.usda": CAMERA_SOURCE_SHA,
    **CANONICAL_UNDERLYING_19_REL_SHA256,
}
CANONICAL_PORTABLE_REL_SHA256: dict[str, str] = {
    "camera_equipped/robotstudio_camera.usda": PORTABLE_ANALYTICAL_SHA,
    "camera_equipped/robotstudio_camera_source.usda": PORTABLE_CAMERA_SOURCE_SHA,
    **CANONICAL_UNDERLYING_19_REL_SHA256,
}


def _semantic_rel_digest(table: Mapping[str, str]) -> str:
    encoded = json.dumps(dict(sorted(table.items())), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


CANONICAL_ORIGINAL_SEMANTIC_DIGEST: str = _semantic_rel_digest(CANONICAL_ORIGINAL_REL_SHA256)
CANONICAL_PORTABLE_SEMANTIC_DIGEST: str = _semantic_rel_digest(CANONICAL_PORTABLE_REL_SHA256)


def _is_clean_rel_posix_key(raw: str) -> bool:
    if not isinstance(raw, str) or not raw or raw.startswith("/") or "\\" in raw:
        return False
    parts = raw.split("/")
    return all(part and part not in (".", "..") for part in parts)


def build_portable_analytical_manifest_payload(*, lineage: str = "portable_relative") -> dict[str, Any]:
    """Return metadata-only root-relative manifest mapping (zero asset bytes or private paths)."""
    if lineage == "portable_relative":
        table = CANONICAL_PORTABLE_REL_SHA256
    elif lineage == "original_content_relocated":
        table = CANONICAL_ORIGINAL_REL_SHA256
    else:
        raise ValueError(f"Unsupported portable manifest lineage {lineage!r}")
    return {
        "schema_version": PORTABLE_MANIFEST_SCHEMA,
        "path_mode": "root_relative",
        "benchmark_physics_unchanged": True,
        "lineage_original_manifest_sha256": MANIFEST_SHA,
        "lineage_original_analytical_sha256": ANALYTICAL_SHA,
        "semantic_dependency_digest": _semantic_rel_digest(table),
        "sha256": dict(sorted(table.items())),
    }


def write_canonical_portable_manifest(
    path: str | Path,
    *,
    expected_sha256: str = PINNED_PORTABLE_MANIFEST_SHA256,
) -> str:
    """Write ``portable_manifest.json`` with canonical UTF-8 LF bytes and verify pinned SHA-256."""
    dst = Path(path)
    raw = (json.dumps(build_portable_analytical_manifest_payload(), indent=2) + "\n").encode("utf-8")
    dst.write_bytes(raw)
    actual = sha(dst)
    _need(
        actual == expected_sha256,
        f"portable_manifest.json SHA mismatch against producer-pinned digest: {actual} != {expected_sha256}",
    )
    return actual

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_JOINT_PARITY_ATTRS: tuple[str, ...] = (
    "LocalPos0",
    "LocalPos1",
    "LocalRot0",
    "LocalRot1",
    "Axis",
    "LowerLimit",
    "UpperLimit",
)


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def sha(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a local file."""
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _load_json_strict(path: Path) -> Any:
    """Parse JSON rejecting duplicate object keys (fail-closed against last-write-wins)."""

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            obj[k] = v
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups)


def resolved(path: str | Path | None, label: str) -> Path:
    """Require an explicit existing local file path and return its resolved ``Path``."""
    _need(path is not None and bool(str(path).strip()), f"explicit {label} required")
    p = Path(path).expanduser().resolve()
    _need(p.is_file(), f"local {label} missing: {p}")
    return p


def build_asset_contract(
    physical: str | Path | None,
    analytical: str | Path | None,
    manifest: str | Path | None,
    manifest_sha: str | None,
) -> dict[str, Any]:
    """Validate and build the exact canonical dual-asset contract dictionary from disk.

    Accepts either:
    - original manifest lineage (``manifest_sha == MANIFEST_SHA`` with exact 21 absolute paths), or
    - portable root-relative manifest (``canonical_portable_analytical_manifest_v1``,
      ``path_mode='root_relative'``) pinned to original lineage SHA-256s and verifying all 21
      root-relative content hashes with symlink-escape containment inside ``asset_root``.
    """
    p = resolved(physical, "cooked physical USD")
    a = resolved(analytical, "authored analytical USD")
    m = resolved(manifest, "authored dependency manifest")
    _need(p != a and p != m and a != m, "cooked physical and authored analytical inputs must be distinct")
    _need(sha(p) == PHYSICAL_SHA, "wrong canonical cooked physical USD hash")
    _need(
        isinstance(manifest_sha, str) and bool(_HEX64_RE.fullmatch(manifest_sha)) and sha(m) == manifest_sha,
        "wrong canonical authored manifest hash",
    )
    doc = _load_json_strict(m)
    _need(isinstance(doc, Mapping), "authored dependency manifest must be a JSON object")
    deps = doc.get("sha256")
    _need(
        doc.get("benchmark_physics_unchanged") is True and isinstance(deps, dict) and len(deps) == 21,
        "authored provenance/dependency inventory mismatch (expected benchmark_physics_unchanged=True and 21 deps)",
    )
    actual_a_sha = sha(a)
    _need(
        a.name == "robotstudio_camera.usda" and a.parent.name == "camera_equipped",
        "authored analytical USD must reside at <asset_root>/camera_equipped/robotstudio_camera.usda",
    )
    asset_root = a.parent.parent.resolve()
    verified_abs: dict[str, str] = {}
    verified_rel: dict[str, str] = {}

    if manifest_sha == MANIFEST_SHA:
        _need(actual_a_sha == ANALYTICAL_SHA, "wrong canonical authored analytical USD hash")
        for raw, digest in deps.items():
            _need(isinstance(raw, str) and bool(raw.strip()), "authored dependency key must be non-empty string")
            dep_path = Path(raw)
            _need(dep_path.is_absolute(), f"manifest must bind resolved local source dependency: {raw}")
            dep_resolved = resolved(dep_path, "authored dependency")
            _need(
                str(dep_resolved) == raw
                and isinstance(digest, str)
                and bool(_HEX64_RE.fullmatch(digest))
                and sha(dep_resolved) == digest,
                f"authored dependency hash changed: {raw}",
            )
            _need(
                dep_resolved.is_relative_to(asset_root),
                f"authored dependency escapes asset_root: {raw}",
            )
            rel_key = dep_resolved.relative_to(asset_root).as_posix()
            verified_abs[raw] = digest
            verified_rel[rel_key] = digest
        _need(
            verified_abs.get(str(a)) == ANALYTICAL_SHA and str(p) not in verified_abs,
            "manifest source identity mismatch",
        )
        _need(
            verified_rel == CANONICAL_ORIGINAL_REL_SHA256,
            "original manifest root-relative semantic dependency map mismatch",
        )
        lineage = "original_absolute"
        sem_digest = CANONICAL_ORIGINAL_SEMANTIC_DIGEST
    elif doc.get("path_mode") == "root_relative":
        _need(
            doc.get("schema_version") == PORTABLE_MANIFEST_SCHEMA
            and doc.get("lineage_original_manifest_sha256") == MANIFEST_SHA
            and doc.get("lineage_original_analytical_sha256") == ANALYTICAL_SHA,
            "portable analytical manifest schema or original lineage mismatch",
        )
        _need(
            m.is_relative_to(asset_root),
            "portable analytical manifest must reside inside asset_root",
        )
        if actual_a_sha == PORTABLE_ANALYTICAL_SHA:
            expected_table = CANONICAL_PORTABLE_REL_SHA256
            lineage = "portable_root_relative"
            sem_digest = CANONICAL_PORTABLE_SEMANTIC_DIGEST
        elif actual_a_sha == ANALYTICAL_SHA:
            expected_table = CANONICAL_ORIGINAL_REL_SHA256
            lineage = "portable_root_relative_original_bytes"
            sem_digest = CANONICAL_ORIGINAL_SEMANTIC_DIGEST
        else:
            raise ValueError("wrong canonical authored analytical USD hash")
        if "semantic_dependency_digest" in doc:
            _need(
                doc.get("semantic_dependency_digest") == sem_digest,
                "portable analytical manifest semantic_dependency_digest mismatch",
            )
        _need(
            set(deps.keys()) == set(expected_table.keys()),
            "portable analytical manifest dependency keys do not match canonical 21-file set",
        )
        for raw, digest in deps.items():
            _need(
                isinstance(raw, str) and _is_clean_rel_posix_key(raw),
                f"portable manifest dependency key must be clean relative POSIX path: {raw!r}",
            )
            _need(
                isinstance(digest, str) and bool(_HEX64_RE.fullmatch(digest)),
                f"portable manifest dependency hash invalid for {raw}",
            )
            dep_resolved = (asset_root / raw).resolve()
            _need(
                dep_resolved.is_relative_to(asset_root),
                f"portable manifest dependency escapes asset_root: {raw}",
            )
            _need(dep_resolved.is_file(), f"local authored dependency missing: {dep_resolved}")
            actual_d = sha(dep_resolved)
            _need(
                actual_d == digest and digest == expected_table[raw],
                f"authored dependency hash changed: {raw}",
            )
            verified_abs[str(dep_resolved)] = actual_d
            verified_rel[raw] = actual_d
        _need(
            verified_abs.get(str(a)) == actual_a_sha and str(p) not in verified_abs,
            "portable manifest source identity mismatch",
        )
    else:
        raise ValueError("wrong canonical authored manifest hash")

    return {
        "schema": SCHEMA,
        "manifest_lineage": lineage,
        "lineage_original_manifest_sha256": MANIFEST_SHA,
        "lineage_original_analytical_sha256": ANALYTICAL_SHA,
        "semantic_dependency_digest": sem_digest,
        "physical_usd_path": str(p),
        "physical_usd_sha256": PHYSICAL_SHA,
        "analytical_usd_path": str(a),
        "analytical_usd_sha256": actual_a_sha,
        "analytical_manifest_path": str(m),
        "analytical_manifest_sha256": manifest_sha,
        "analytical_dependencies": verified_abs,
        "analytical_dependencies_relative": dict(sorted(verified_rel.items())),
    }


def dual_asset_contract_digest(contract: Mapping[str, Any]) -> str:
    """Return deterministic SHA-256 digest of a canonical dual-asset contract dictionary."""
    _need(isinstance(contract, Mapping), "explicit dual asset contract required")
    payload = json.dumps(dict(contract), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_asset_contract(contract: Mapping[str, Any] | None, physical: str | Path | None) -> dict[str, Any]:
    """Rehash physical, analytical, manifest, and all 21 dependency files and assert exact match."""
    _need(isinstance(contract, Mapping), "explicit dual asset contract required")
    _need(contract.get("schema") == SCHEMA, "dual asset contract schema mismatch")
    p = resolved(physical, "physical USD")
    _need(str(p) == contract.get("physical_usd_path"), "physical path differs from contract")
    actual = build_asset_contract(
        p,
        contract.get("analytical_usd_path"),
        contract.get("analytical_manifest_path"),
        contract.get("analytical_manifest_sha256"),
    )
    _need(actual == dict(contract), "dual asset contract changed")
    return actual


def make_calibrated_model(contract: Mapping[str, Any] | None, physical: str | Path | None) -> tuple[Any, dict[str, Any]]:
    """Verify exact dual sources, composed authored layers, 6-joint parity, and 17-mesh calibration."""
    from pxr import Usd, UsdPhysics

    from .so101_model import JOINT_NAMES, SO101Model, calibrate

    d = verify_asset_contract(contract, physical)
    model = SO101Model(d["analytical_usd_path"])
    stage = model.stage
    root = stage.GetDefaultPrim()
    used = {str(Path(layer.realPath).resolve()) for layer in stage.GetUsedLayers() if not layer.anonymous}
    _need(
        len(used) == 19
        and used <= set(d["analytical_dependencies"])
        and d["analytical_usd_path"] in used,
        "composed analytical layer dependency mismatch",
    )
    phys = Usd.Stage.Open(d["physical_usd_path"])
    _need(phys is not None, "physical USD missing stage")
    r2 = phys.GetDefaultPrim()
    for jname in JOINT_NAMES:
        j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{root.GetPath()}/joints/{jname}"))
        k = UsdPhysics.RevoluteJoint(phys.GetPrimAtPath(f"{r2.GetPath()}/joints/{jname}"))
        _need(bool(j) and bool(k), f"missing canonical joint {jname}")
        for field in _JOINT_PARITY_ATTRS:
            _need(
                getattr(j, f"Get{field}Attr")().Get() == getattr(k, f"Get{field}Attr")().Get(),
                f"analytic/physical joint mismatch {jname} {field}",
            )
        _need(
            j.GetBody0Rel().GetTargets() == k.GetBody0Rel().GetTargets()
            and j.GetBody1Rel().GetTargets() == k.GetBody1Rel().GetTargets(),
            f"joint link identity mismatch {jname}",
        )
    report = calibrate(model)
    _need(
        len(model.meshes) == 17
        and np.array_equal(
            np.asarray(report["tcp_position_gripper_m"], dtype=np.float64),
            np.asarray(CANONICAL_TCP_POSITION_GRIPPER_M, dtype=np.float64),
        ),
        "authored calibrated TCP mismatch",
    )
    proof: dict[str, Any] = {
        "manifest_lineage": d["manifest_lineage"],
        "semantic_dependency_digest": d["semantic_dependency_digest"],
        "analytical_meshes": len(model.meshes),
        "composed_layers": sorted(used),
        "verified_dependency_count": len(d["analytical_dependencies"]),
        "exact_joint_parity": True,
        "calibration": report,
    }
    return model, proof


def check_stage1_dual_evidence(
    receipt: str | Path,
    owner: str | Path,
    contract: Mapping[str, Any] | None,
    physical: str | Path | None,
) -> dict[str, Any]:
    """Rehash actual source files and verify receipt, owner, worker spec, and worker result bindings."""
    d = verify_asset_contract(contract, physical)
    r = resolved(receipt, "Stage 1 receipt")
    o = resolved(owner, "Stage 1 owner receipt")
    rd = _load_json_strict(r)
    od = _load_json_strict(o)
    _need(isinstance(rd, Mapping) and isinstance(od, Mapping), "Stage 1 receipt and owner receipt must be JSON objects")
    _need(
        rd.get("provenance", {}).get("dual_asset_contract") == d,
        "Stage1 analytical receipt identity absent/mismatch",
    )
    _need(
        od.get("dual_asset_contract") == d,
        "Stage1 owner analytical identity absent/mismatch",
    )
    _, proof = make_calibrated_model(d, physical)
    _need(
        rd.get("provenance", {}).get("analytical_calibration_proof") == proof,
        "Stage1 actual authored calibration proof absent/mismatch",
    )
    artifacts = od.get("artifacts")
    _need(isinstance(artifacts, Mapping), "Stage1 owner receipt missing artifacts object")
    for key in ("stage1_worker_spec", "stage1_worker_result"):
        raw_p = artifacts.get(f"{key}_path")
        exp_sha = artifacts.get(f"{key}_sha256")
        _need(isinstance(raw_p, str) and bool(raw_p.strip()), f"Stage1 owner missing artifacts.{key}_path")
        _need(isinstance(exp_sha, str) and bool(_HEX64_RE.fullmatch(exp_sha)), f"Stage1 owner missing artifacts.{key}_sha256")
        p = Path(raw_p)
        rp = (p if p.is_absolute() else o.parent / p).resolve()
        _need(rp.is_file(), f"Stage1 dual child artifact missing: {rp}")
        _need(sha(rp) == exp_sha, f"Stage1 dual child artifact hash mismatch: {key}")
        doc = _load_json_strict(rp)
        _need(isinstance(doc, Mapping), f"Stage1 dual child artifact must be JSON object: {key}")
        got = doc.get("dual_asset_contract") if key.endswith("spec") else doc.get("provenance", {}).get("dual_asset_contract")
        _need(got == d, f"Stage1 dual child artifact contract mismatch {key}")
        if key.endswith("result"):
            _need(
                doc.get("provenance", {}).get("analytical_calibration_proof") == proof,
                "Stage1 worker actual authored calibration proof mismatch",
            )
    return d


__all__ = [
    "ANALYTICAL_SHA",
    "CAMERA_SOURCE_SHA",
    "CANONICAL_ORIGINAL_REL_SHA256",
    "CANONICAL_ORIGINAL_SEMANTIC_DIGEST",
    "CANONICAL_PORTABLE_REL_SHA256",
    "CANONICAL_PORTABLE_SEMANTIC_DIGEST",
    "CANONICAL_TCP_POSITION_GRIPPER_M",
    "CANONICAL_UNDERLYING_19_REL_SHA256",
    "MANIFEST_SHA",
    "PHYSICAL_SHA",
    "PORTABLE_ANALYTICAL_SHA",
    "PORTABLE_CAMERA_SOURCE_SHA",
    "PORTABLE_MANIFEST_SCHEMA",
    "SCHEMA",
    "build_asset_contract",
    "build_portable_analytical_manifest_payload",
    "check_stage1_dual_evidence",
    "dual_asset_contract_digest",
    "make_calibrated_model",
    "resolved",
    "sha",
    "verify_asset_contract",
]
