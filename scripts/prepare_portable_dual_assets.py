#!/usr/bin/env python3
"""Prepare exact already-licensed local canonical assets in a NEW private tree; CPU only."""
from __future__ import annotations
import argparse, hashlib, json, re, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bimanual_so101.core import dual_assets as da

WRAPPERS = {
    'camera_equipped/robotstudio_camera.usda': {b'standard': b'../standard/', b'camera_equipped': b'./'},
    'camera_equipped/robotstudio_camera_source.usda': {b'sysid_camera': b'../sysid_camera/'},
}

def need(ok, message):
    if not ok: raise ValueError(message)

def normalize_wrapper(rel, raw):
    digest = hashlib.sha256(raw).hexdigest()
    expected = da.CANONICAL_PORTABLE_REL_SHA256[rel]
    if digest == expected: return raw
    need(digest == da.CANONICAL_ORIGINAL_REL_SHA256[rel], f'noncanonical authored wrapper: {rel}')
    prefixes = WRAPPERS[rel]
    def repl(match):
        kind, suffix = match.group(1), match.group(2)
        need(kind in prefixes, f'unexpected original absolute reference: {rel}')
        return b'@' + prefixes[kind] + suffix + b'@'
    # Only known original bytes are rewritten. The exact closed-set portable digest is mandatory.
    result = re.sub(rb'@/[^@\r\n]+/(standard|camera_equipped|sysid_camera)/([^@\r\n]+)@', repl, raw)
    need(hashlib.sha256(result).hexdigest() == expected, f'portable wrapper hash mismatch: {rel}')
    return result

def audit_inputs(source_root, physical, out):
    src = Path(source_root).expanduser().resolve(); phys = Path(physical).expanduser().resolve(); dst = Path(out).expanduser().resolve()
    need(src.is_dir(), 'licensed source root missing')
    need(phys.is_file() and da.sha(phys) == da.PHYSICAL_SHA, 'wrong canonical cooked physical USD')
    need(not dst.exists() and not Path(out).expanduser().is_symlink(), 'destination must be a new, nonexistent private tree')
    need(not dst.is_relative_to(src) and not src.is_relative_to(dst) and not phys.is_relative_to(dst), 'destination must be separate from source inputs')
    rows = {}; wrappers = {}
    for rel, expected in da.CANONICAL_PORTABLE_REL_SHA256.items():
        p = (src / rel).resolve(); need(p.is_relative_to(src) and p.is_file(), f'missing or escaping licensed dependency: {rel}')
        h = da.sha(p); rows[rel] = h
        if rel in WRAPPERS: wrappers[rel] = normalize_wrapper(rel, p.read_bytes())
        else: need(h == expected, f'licensed dependency hash mismatch: {rel}')
    return src, phys, dst, rows, wrappers

def prepare(source_root, physical, out, apply=False):
    src, phys, dst, rows, wrappers = audit_inputs(source_root, physical, out)
    result = {'status':'CPU_INPUT_PREVIEW_PASS_NOT_CALIBRATED', 'source_root':str(src), 'out_dir':str(dst), 'verified_input_count':len(rows), 'physical_sha256':da.PHYSICAL_SHA, 'gpu_touched':False, 'physical_certification':False, 'local_copy_performed':False}
    if not apply: return result
    # No download, no remote target, no in-place mutation; preserve failed fresh output for diagnostics.
    need(dst.parent.is_dir(), 'destination parent must already exist')
    dst.mkdir(mode=0o700)
    for rel, expected in da.CANONICAL_PORTABLE_REL_SHA256.items():
        p=dst/rel; p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        if rel in wrappers: p.write_bytes(wrappers[rel])
        else: shutil.copyfile(src/rel,p)
        p.chmod(0o600); need(da.sha(p)==expected,f'copied dependency mismatch: {rel}')
    ph=dst/'source_physx_native_hulls_GEOMETRY_ONLY.usd'; shutil.copyfile(phys,ph); ph.chmod(0o600)
    an=dst/'camera_equipped/robotstudio_camera.usda'; ma=dst/'camera_equipped/portable_manifest.json'
    msh=da.write_canonical_portable_manifest(ma, expected_sha256=PINNED_PORTABLE_MANIFEST_SHA256); ma.chmod(0o600)
    c=da.build_asset_contract(ph,an,ma,msh); _, proof=da.make_calibrated_model(c,ph)
    need(da.sha(phys)==da.PHYSICAL_SHA and all(da.sha(src/k)==v for k,v in rows.items()), 'source input changed during preparation')
    result.update(status='CPU_PORTABLE_COMPOSITION_PASS_NOT_PHYSICAL',local_copy_performed=True,physical_usd_path=str(ph),analytical_usd_path=str(an),analytical_manifest_path=str(ma),analytical_manifest_sha256=msh,dual_asset_contract_digest=da.dual_asset_contract_digest(c),calibration_proof=proof,original_inputs_unchanged=True)
    rp=dst/'portable_preparation_receipt.json';rp.write_bytes((json.dumps(result,indent=2)+'\n').encode('utf-8'));rp.chmod(0o600)
    return result

PINNED_PORTABLE_MANIFEST_SHA256 = da.PINNED_PORTABLE_MANIFEST_SHA256
PINNED_BOX_MANIFEST_SHA256 = "6b7de99c9f7e4d74bca1f0741a2fdf32aaa0fcdf1bf45030cbb77ae7903dabca"
LEGACY_BOX_MANIFEST_SHA256 = "138493ef88f8fd8cffe6b0a7b5fdcaffaacff025ab5195ebecef3dd867fa3ce2"
DEFAULT_ASSETS_HF_REPO = "rynem8/so101-newton-assets"
DEFAULT_ASSETS_HF_REVISION = "1fb06e073937dbce5c363fd9750130aac0e85bff"
DEFAULT_ASSETS_HF_REF = f"{DEFAULT_ASSETS_HF_REPO}@{DEFAULT_ASSETS_HF_REVISION}"


def _parse_hf_repo_ref(repo_ref: str, revision: str | None) -> tuple[str, str | None]:
    raw = str(repo_ref).strip()
    if "@" in raw:
        rid, pinned = raw.split("@", 1)
        rid = rid.strip()
        pinned = pinned.strip()
        need(bool(rid) and "/" in rid and bool(pinned), f"invalid Hugging Face repo@revision ref: {repo_ref!r}")
        if revision is not None and str(revision).strip() and str(revision).strip() != pinned:
            raise ValueError(f"conflicting revision: ref pins {pinned!r} but --revision={revision!r}")
        return rid, pinned
    need(bool(raw) and "/" in raw, f"invalid Hugging Face repo_id: {repo_ref!r}")
    rev = str(revision).strip() if revision is not None and str(revision).strip() else None
    if raw == DEFAULT_ASSETS_HF_REPO and rev is None:
        rev = DEFAULT_ASSETS_HF_REVISION
    return raw, rev


def verify_portable_bundle(bundle_dir: Path, *, expected_manifest_sha256: str = PINNED_PORTABLE_MANIFEST_SHA256) -> dict[str, object]:
    """Verify all 21 dependencies + physical USD against the PRODUCER-PINNED manifest SHA-256."""
    root = Path(bundle_dir).expanduser().resolve()
    need(root.is_dir(), f"portable bundle directory missing: {root}")
    phys = root / "source_physx_native_hulls_GEOMETRY_ONLY.usd"
    an = root / "camera_equipped/robotstudio_camera.usda"
    ma = root / "camera_equipped/portable_manifest.json"
    for p, label in ((phys, "physical USD"), (an, "analytical wrapper USD"), (ma, "portable_manifest.json")):
        need(p.is_file(), f"missing {label}: {p}")
    actual_ma_sha = da.sha(ma)
    need(
        actual_ma_sha == expected_manifest_sha256,
        f"portable_manifest.json SHA mismatch against producer-pinned digest: {actual_ma_sha} != {expected_manifest_sha256}",
    )
    contract = da.build_asset_contract(phys, an, ma, expected_manifest_sha256)
    dep_rows: dict[str, str] = {}
    for rel, expected in da.CANONICAL_PORTABLE_REL_SHA256.items():
        fp = (root / rel).resolve()
        need(fp.is_relative_to(root) and fp.is_file(), f"missing or escaping bundle dependency: {rel}")
        got = da.sha(fp)
        need(got == expected, f"bundle dependency hash mismatch for {rel}: {got} != {expected}")
        dep_rows[rel] = got
    return {
        "status": "PASS_PORTABLE_BUNDLE_VERIFIED",
        "bundle_dir": str(root),
        "verified_dependency_count": len(dep_rows),
        "physical_sha256": da.PHYSICAL_SHA,
        "portable_manifest_sha256": actual_ma_sha,
        "expected_manifest_sha256": expected_manifest_sha256,
        "dual_asset_contract_digest": da.dual_asset_contract_digest(contract),
        "gpu_touched": False,
    }


def _download_hf_subdir(
    repo_id: str,
    revision: str | None,
    subdir: str,
    dst: Path,
    *,
    download_fn: object | None = None,
    max_attempts: int = 3,
) -> None:
    import os
    import tempfile

    need(not dst.exists() or (dst.is_dir() and not any(dst.iterdir())), f"destination must be empty or nonexistent: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".so101_hf_boot_", dir=str(dst.parent)) as tmp_root:
        tmp_path = Path(tmp_root)
        if download_fn is None:
            prev_xet = os.environ.get("HF_HUB_DISABLE_XET")
            # On Windows, default straight to sequential non-Xet transfer to avoid HTTPX2/Xet stalls.
            disable_xet = os.name == "nt"
            workers = 1 if os.name == "nt" else 4
            if disable_xet:
                os.environ["HF_HUB_DISABLE_XET"] = "1"
            import huggingface_hub.constants as hf_constants  # type: ignore[import-not-found]
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

            prev_const_xet = getattr(hf_constants, "HF_HUB_DISABLE_XET", None)
            last_exc: Exception | None = None
            try:
                for attempt in range(max(1, int(max_attempts))):
                    if disable_xet:
                        os.environ["HF_HUB_DISABLE_XET"] = "1"
                        hf_constants.HF_HUB_DISABLE_XET = True
                    try:
                        snapshot_download(
                            repo_id=repo_id,
                            repo_type="dataset",
                            revision=revision,
                            allow_patterns=f"{subdir}/**",
                            local_dir=str(tmp_path),
                            max_workers=workers,
                        )
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        # Fall back to sequential non-Xet retry on any transient/Xet/HTTPX2 error.
                        disable_xet = True
                        workers = 1
                        if attempt + 1 >= max(1, int(max_attempts)):
                            raise
                if last_exc is not None:
                    raise last_exc
            finally:
                if prev_xet is None:
                    os.environ.pop("HF_HUB_DISABLE_XET", None)
                else:
                    os.environ["HF_HUB_DISABLE_XET"] = prev_xet
                if prev_const_xet is not None:
                    hf_constants.HF_HUB_DISABLE_XET = prev_const_xet
        else:
            try:
                download_fn(
                    repo_id=repo_id,
                    revision=revision,
                    local_dir=str(tmp_path),
                    repo_type="dataset",
                    allow_patterns=f"{subdir}/**",
                )  # type: ignore[operator]
            except TypeError:
                download_fn(repo_id=repo_id, revision=revision, local_dir=str(tmp_path))  # type: ignore[operator]
        nested = tmp_path / subdir
        src_root = nested if nested.is_dir() else tmp_path
        dst.mkdir(parents=True, exist_ok=True)
        for item in list(src_root.iterdir()):
            if item.name == ".cache":
                continue
            shutil.move(str(item), str(dst / item.name))


def bootstrap_hf_bundle(
    repo_id: str,
    out_dir: Path,
    *,
    revision: str | None = None,
    expected_manifest_sha256: str = PINNED_PORTABLE_MANIFEST_SHA256,
    download_fn: object | None = None,
) -> dict[str, object]:
    """Explicit opt-in HF asset pack bootstrap followed by full 21-dependency SHA-256 verification.

    Never called automatically during CPU tests or planning. Refuses non-empty target directories
    and fails closed if any downloaded file drifts from the producer-pinned canonical digests.
    """
    rid, rev = _parse_hf_repo_ref(repo_id, revision)
    dst = Path(out_dir).expanduser().resolve()
    _download_hf_subdir(rid, rev, "portable_dual_assets", dst, download_fn=download_fn)
    rep = verify_portable_bundle(dst, expected_manifest_sha256=expected_manifest_sha256)
    rep["bootstrap_repo_id"] = rid
    rep["bootstrap_revision"] = rev
    return rep


def bootstrap_box_source_bundle(
    repo_id: str,
    out_dir: Path,
    *,
    revision: str | None = None,
    expected_manifest_sha256: str = PINNED_BOX_MANIFEST_SHA256,
    download_fn: object | None = None,
) -> dict[str, object]:
    """Explicit opt-in HF bootstrap for ``handled_box_source_bundle`` + ``SourceBundle.load`` check."""
    rid, rev = _parse_hf_repo_ref(repo_id, revision)
    dst = Path(out_dir).expanduser().resolve()
    _download_hf_subdir(rid, rev, "handled_box_source_bundle", dst, download_fn=download_fn)
    manifest_p = dst / "manifest.json"
    need(manifest_p.is_file(), f"missing box source manifest.json: {manifest_p}")
    actual_sha = da.sha(manifest_p)
    need(
        actual_sha == expected_manifest_sha256,
        f"handled_box_source_bundle manifest.json SHA mismatch against producer-pinned digest: {actual_sha} != {expected_manifest_sha256}",
    )
    from bimanual_so101.factory.handled_box.bundle import SourceBundle

    sb = SourceBundle.load(dst)
    return {
        "status": "PASS_BOX_SOURCE_BUNDLE_VERIFIED",
        "bundle_dir": str(dst),
        "manifest_sha256": actual_sha,
        "expected_manifest_sha256": expected_manifest_sha256,
        "bundle_type": type(sb).__name__,
        "bootstrap_repo_id": rid,
        "bootstrap_revision": rev,
        "gpu_touched": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-bundle", type=Path, default=None, help="Verify all 21 dependencies in a prepared portable_dual_assets dir against the producer-pinned manifest SHA-256.")
    p.add_argument("--bootstrap-hf", nargs="?", const=DEFAULT_ASSETS_HF_REF, default=None, help=f"Explicit opt-in Hugging Face dataset repo[@rev] to download portable_dual_assets into --out-dir and SHA-256 verify (default when flag passed bare: {DEFAULT_ASSETS_HF_REF}).")
    p.add_argument("--bootstrap-box-source", nargs="?", const=DEFAULT_ASSETS_HF_REF, default=None, help=f"Explicit opt-in Hugging Face dataset repo[@rev] to download handled_box_source_bundle into --out-dir and verify via SourceBundle.load (default when flag passed bare: {DEFAULT_ASSETS_HF_REF}).")
    p.add_argument("--revision", default=None, help="Optional pinned Git revision/SHA for --bootstrap-hf / --bootstrap-box-source.")
    p.add_argument("--expected-manifest-sha256", default=PINNED_PORTABLE_MANIFEST_SHA256, help="Producer-pinned portable_manifest.json SHA-256.")
    p.add_argument("--licensed-source-root", type=Path, default=None)
    p.add_argument("--physical-usd", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--prepare", action="store_true", help="Copy verified local inputs only; otherwise no-write CPU preview.")
    a = p.parse_args()
    try:
        if a.verify_bundle is not None:
            print(json.dumps(verify_portable_bundle(a.verify_bundle, expected_manifest_sha256=a.expected_manifest_sha256), indent=2))
            return 0
        if a.bootstrap_hf is not None:
            if a.out_dir is None:
                p.error("--bootstrap-hf requires --out-dir <empty_or_new_dir>.")
            print(json.dumps(bootstrap_hf_bundle(a.bootstrap_hf, a.out_dir, revision=a.revision, expected_manifest_sha256=a.expected_manifest_sha256), indent=2))
            return 0
        if a.bootstrap_box_source is not None:
            if a.out_dir is None:
                p.error("--bootstrap-box-source requires --out-dir <empty_or_new_dir>.")
            print(json.dumps(bootstrap_box_source_bundle(a.bootstrap_box_source, a.out_dir, revision=a.revision), indent=2))
            return 0
        if a.licensed_source_root is None or a.physical_usd is None or a.out_dir is None:
            p.error("Provide --verify-bundle <dir>, --bootstrap-hf [repo[@rev]] --out-dir <dir>, --bootstrap-box-source [repo[@rev]] --out-dir <dir>, OR all three of --licensed-source-root, --physical-usd, and --out-dir.")
        print(json.dumps(prepare(a.licensed_source_root, a.physical_usd, a.out_dir, a.prepare), indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "HOLD_PORTABLE_PREPARATION", "error": str(exc), "gpu_touched": False, "physical_certification": False}, indent=2))
        return 4
if __name__=='__main__':raise SystemExit(main())
