"""Pure Python stdlib bootstrap doctor check (zero third-party imports).

Designed so ``scripts/so101_factory.py doctor`` always executes cleanly even on a bare
Python interpreter missing ``numpy``, ``scipy``, ``pyarrow``, ``yaml``, ``PIL``, ``pxr``,
or ``torch``. Never touches GPUs, downloads assets, or falls back to sibling directories.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

_DEFAULT_REPO_ROOT: Path = Path(__file__).resolve().parents[3]
_PHYSICAL_USD_FILENAME = "source_physx_native_hulls_GEOMETRY_ONLY.usd"
_ROBOT_USD_ENV_VAR = "SO101_ROBOT_USD_PATH"
_EXPECTED_PHYSICAL_SHA = "0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9"
_EXPECTED_ANALYTICAL_SHA = "00b495bae428252d4683036117e0f551f46e82d197bd16755ea90b9547d6b6a3"
_EXPECTED_CAMERA_SOURCE_SHA = "62320a752a4abcff1e95759a5cc7299b52a66d8230bf8a1766be8b276bbba2d4"
_EXPECTED_MANIFEST_SHA = "01a2d0f0bf552e93f1dbbcad39bd7084b7d9bcb884ea4894dd1a73579998819c"
_EXPECTED_PORTABLE_ANALYTICAL_SHA = "7b87484c1fb307fc19beffbd3b8e61cb997c6fba12e6bac99d36b01fdeff386b"
_EXPECTED_PORTABLE_CAMERA_SOURCE_SHA = "a36fbfe73a34d9db423c625eb905a380dfccd8ea51aee9cc50431fa722cc76a8"
_PORTABLE_MANIFEST_SCHEMA = "canonical_portable_analytical_manifest_v1"
_UNDERLYING_19_REL_SHA256: dict[str, str] = {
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
_ORIGINAL_REL_SHA256: dict[str, str] = {
    "camera_equipped/robotstudio_camera.usda": _EXPECTED_ANALYTICAL_SHA,
    "camera_equipped/robotstudio_camera_source.usda": _EXPECTED_CAMERA_SOURCE_SHA,
    **_UNDERLYING_19_REL_SHA256,
}
_PORTABLE_REL_SHA256: dict[str, str] = {
    "camera_equipped/robotstudio_camera.usda": _EXPECTED_PORTABLE_ANALYTICAL_SHA,
    "camera_equipped/robotstudio_camera_source.usda": _EXPECTED_PORTABLE_CAMERA_SOURCE_SHA,
    **_UNDERLYING_19_REL_SHA256,
}


def _is_clean_rel_posix_stdlib(raw: str) -> bool:
    if not isinstance(raw, str) or not raw or raw.startswith("/") or "\\" in raw:
        return False
    parts = raw.split("/")
    return all(part and part not in (".", "..") for part in parts)


def _semantic_digest_stdlib(table: dict[str, str]) -> str:
    payload = json.dumps(dict(sorted(table.items())), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _load_json_strict(path: Path) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            obj[k] = v
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups)


def _expand_pool_seeds(pool_entry: dict[str, Any]) -> set[int]:
    out: set[int] = set()
    for s in pool_entry.get("seeds", ()):
        out.add(int(s))
    for rng in pool_entry.get("ranges", ()):
        lo, hi = int(rng[0]), int(rng[1])
        out.update(range(lo, hi + 1))
    return out


def _verify_seed_splits_stdlib(repo_root: Path) -> dict[str, Any]:
    splits_path = repo_root / "manifests" / "seed_splits.json"
    if not splits_path.is_file():
        return {"disjoint": False, "pool_counts": {}, "overlaps": {}, "error": f"Missing {splits_path.name}"}
    doc = _load_json_strict(splits_path)
    pools = doc.get("pools", {}) if isinstance(doc, dict) else {}
    expanded: dict[str, set[int]] = {}
    pool_counts: dict[str, int] = {}
    for name, entry in sorted(pools.items()):
        seeds = _expand_pool_seeds(entry)
        expanded[name] = seeds
        pool_counts[name] = len(seeds)
    overlaps: dict[str, list[int]] = {}
    names = sorted(expanded.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            inter = sorted(expanded[a] & expanded[b])
            if inter:
                overlaps[f"{a}&{b}"] = inter[:16]
    return {"disjoint": not overlaps, "pool_counts": pool_counts, "overlaps": overlaps}


def _resolve_physical_usd_stdlib(repo_root: Path, override: str | Path | None) -> Path:
    if override is not None and str(override).strip():
        return Path(override).expanduser().resolve()
    env_val = os.environ.get(_ROBOT_USD_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (repo_root / "assets" / "local" / _PHYSICAL_USD_FILENAME).resolve()


def _check_module_spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _verify_dual_asset_stdlib(
    physical: Path,
    analytical_usd_path: str | Path | None,
    analytical_manifest_path: str | Path | None,
    analytical_manifest_sha256: str | None,
) -> dict[str, Any]:
    supplied = [
        analytical_usd_path is not None and bool(str(analytical_usd_path).strip()),
        analytical_manifest_path is not None and bool(str(analytical_manifest_path).strip()),
        analytical_manifest_sha256 is not None and bool(str(analytical_manifest_sha256).strip()),
    ]
    if not any(supplied):
        return {"status": "not_supplied", "verified": False, "error": None}
    if not all(supplied):
        return {
            "status": "incomplete",
            "verified": False,
            "error": "Provide all three: --analytical-usd-path, --analytical-manifest-path, --analytical-manifest-sha256.",
        }
    try:
        if not physical.is_file():
            raise FileNotFoundError(f"Physical USD missing: {physical}")
        a_path = Path(analytical_usd_path).expanduser().resolve()  # type: ignore[arg-type]
        m_path = Path(analytical_manifest_path).expanduser().resolve()  # type: ignore[arg-type]
        if not a_path.is_file():
            raise FileNotFoundError(f"Analytical USD missing: {a_path}")
        if not m_path.is_file():
            raise FileNotFoundError(f"Analytical manifest missing: {m_path}")
        if physical == a_path or physical == m_path or a_path == m_path:
            raise ValueError("Physical USD, analytical USD, and analytical manifest must be distinct files")
        p_sha = _sha256_file(physical)
        a_sha = _sha256_file(a_path)
        m_sha = _sha256_file(m_path)
        if p_sha != _EXPECTED_PHYSICAL_SHA:
            raise ValueError(f"Physical USD SHA mismatch: {p_sha}")
        exp_m_sha = str(analytical_manifest_sha256)
        if len(exp_m_sha) != 64 or any(ch not in "0123456789abcdef" for ch in exp_m_sha) or m_sha != exp_m_sha:
            raise ValueError(f"Analytical manifest SHA mismatch: {m_sha}")
        doc = _load_json_strict(m_path)
        deps = doc.get("sha256") if isinstance(doc, dict) else None
        if not (isinstance(doc, dict) and doc.get("benchmark_physics_unchanged") is True and isinstance(deps, dict) and len(deps) == 21):
            raise ValueError("Analytical manifest must have benchmark_physics_unchanged=True and exactly 21 dependencies")
        if a_path.name != "robotstudio_camera.usda" or a_path.parent.name != "camera_equipped":
            raise ValueError("Analytical USD must reside at <asset_root>/camera_equipped/robotstudio_camera.usda")
        asset_root = a_path.parent.parent.resolve()
        if m_sha == _EXPECTED_MANIFEST_SHA:
            if a_sha != _EXPECTED_ANALYTICAL_SHA:
                raise ValueError(f"Analytical USD SHA mismatch: {a_sha}")
            rel_seen: dict[str, str] = {}
            for raw, digest in deps.items():
                dp = Path(raw)
                if not dp.is_absolute() or not dp.is_file() or str(dp.resolve()) != raw:
                    raise ValueError(f"Invalid/missing dependency in manifest: {raw}")
                if not dp.resolve().is_relative_to(asset_root):
                    raise ValueError(f"Dependency escapes asset_root: {raw}")
                if _sha256_file(dp) != digest:
                    raise ValueError(f"Dependency SHA mismatch: {raw}")
                rel_seen[dp.resolve().relative_to(asset_root).as_posix()] = digest
            if deps.get(str(a_path)) != _EXPECTED_ANALYTICAL_SHA or str(physical) in deps:
                raise ValueError("Analytical manifest source identity mismatch")
            if rel_seen != _ORIGINAL_REL_SHA256:
                raise ValueError("Original manifest root-relative semantic map mismatch")
            lineage = "original_absolute"
            sem_digest = _semantic_digest_stdlib(_ORIGINAL_REL_SHA256)
        elif doc.get("path_mode") == "root_relative":
            if (
                doc.get("schema_version") != _PORTABLE_MANIFEST_SCHEMA
                or doc.get("lineage_original_manifest_sha256") != _EXPECTED_MANIFEST_SHA
                or doc.get("lineage_original_analytical_sha256") != _EXPECTED_ANALYTICAL_SHA
            ):
                raise ValueError("Portable analytical manifest schema or lineage mismatch")
            if not m_path.is_relative_to(asset_root):
                raise ValueError("Portable analytical manifest must reside inside asset_root")
            if a_sha == _EXPECTED_PORTABLE_ANALYTICAL_SHA:
                exp_table = _PORTABLE_REL_SHA256
                lineage = "portable_root_relative"
            elif a_sha == _EXPECTED_ANALYTICAL_SHA:
                exp_table = _ORIGINAL_REL_SHA256
                lineage = "portable_root_relative_original_bytes"
            else:
                raise ValueError(f"Analytical USD SHA mismatch: {a_sha}")
            sem_digest = _semantic_digest_stdlib(exp_table)
            if "semantic_dependency_digest" in doc and doc.get("semantic_dependency_digest") != sem_digest:
                raise ValueError("Portable analytical manifest semantic_dependency_digest mismatch")
            if set(deps.keys()) != set(exp_table.keys()):
                raise ValueError("Portable analytical manifest dependency keys mismatch canonical 21-file set")
            for raw, digest in deps.items():
                if not _is_clean_rel_posix_stdlib(raw):
                    raise ValueError(f"Invalid portable dependency key: {raw!r}")
                dp = (asset_root / raw).resolve()
                if not dp.is_relative_to(asset_root) or not dp.is_file():
                    raise ValueError(f"Missing or escaping portable dependency: {raw}")
                actual_d = _sha256_file(dp)
                if actual_d != digest or digest != exp_table[raw]:
                    raise ValueError(f"Dependency SHA mismatch: {raw}")
        else:
            raise ValueError(f"Analytical manifest SHA mismatch: {m_sha}")
        return {
            "status": "verified",
            "verified": True,
            "manifest_lineage": lineage,
            "semantic_dependency_digest": sem_digest,
            "verified_dependency_count": len(deps),
            "physical_usd_sha256": p_sha,
            "analytical_usd_sha256": a_sha,
            "analytical_manifest_sha256": m_sha,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "verified": False, "error": f"{type(exc).__name__}: {exc}"}


def run_stdlib_doctor(
    repo_root: Path | None = None,
    *,
    robot_usd_path: str | Path | None = None,
    analytical_usd_path: str | Path | None = None,
    analytical_manifest_path: str | Path | None = None,
    analytical_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Run stdlib-only environment, asset SHA, seed-split, and optional dual-asset checks."""
    root = (_DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root)).resolve()
    deps = {
        name: _check_module_spec(name)
        for name in ("numpy", "scipy", "pyarrow", "PIL", "yaml", "pytest")
    }
    opt_sim_deps = {
        name: _check_module_spec(name)
        for name in ("pxr", "torch", "isaaclab", "ovphysx", "ovrtx", "warp", "newton")
    }
    bins = {name: shutil.which(name) is not None for name in ("ffmpeg", "ffprobe")}

    manifest_path = root / "configs" / "asset_manifest.json"
    bundled_ok = True
    bundled_rows: list[dict[str, Any]] = []
    if manifest_path.is_file():
        asset_manifest = _load_json_strict(manifest_path)
        for entry in asset_manifest.get("bundled_assets", ()):
            fp = root / entry["path"]
            ok = fp.is_file() and _sha256_file(fp) == entry["sha256"]
            bundled_ok = bundled_ok and ok
            bundled_rows.append({"path": entry["path"], "ok": ok})
    else:
        bundled_ok = False

    physical_usd = _resolve_physical_usd_stdlib(root, robot_usd_path)
    physical_present = physical_usd.is_file()
    physical_sha = _sha256_file(physical_usd) if physical_present else None
    dual_status = _verify_dual_asset_stdlib(
        physical_usd,
        analytical_usd_path,
        analytical_manifest_path,
        analytical_manifest_sha256,
    )
    splits = _verify_seed_splits_stdlib(root)
    dual_ok = dual_status["status"] in ("not_supplied", "verified")
    cpu_ready = all(deps[k] for k in ("numpy", "scipy", "pyarrow")) and bundled_ok and bool(splits["disjoint"]) and dual_ok

    return {
        "ok": cpu_ready,
        "stdlib_bootstrap": True,
        "python": sys.version.split()[0],
        "cpu_dependencies": deps,
        "optional_sim_dependencies": opt_sim_deps,
        "media_binaries": bins,
        "bundled_assets": bundled_rows,
        "external_robot_usd_present": physical_present,
        "external_robot_usd_sha256_matches_canonical": (physical_sha == _EXPECTED_PHYSICAL_SHA) if physical_present else False,
        "dual_asset_status": dual_status,
        "seed_splits_disjoint": bool(splits["disjoint"]),
        "seed_split_pool_counts": splits["pool_counts"],
        "gpu_touched": False,
        "next_steps": [
            "python3 scripts/so101_factory.py list",
            "python3 scripts/so101_factory.py inspect --task cube_handover_v1 --profile canonical_n16_32g",
            "python3 scripts/so101_factory.py plan --task cube_stack_v1 --count 1 --seed-base 985100 --allow-unqualified",
        ],
    }


__all__ = ["run_stdlib_doctor"]
