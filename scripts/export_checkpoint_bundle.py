#!/usr/bin/env python3
"""Verify and export a portable SHA-256 checkpoint release manifest (CPU-only, no upload)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

_FORBIDDEN_TEXT_RES = (
    re.compile("/home/" + r"[A-Za-z0-9_.-]+"),
    re.compile("ghp" + r"_[A-Za-z0-9]{20,}"),
    re.compile("hf" + r"_[A-Za-z0-9]{20,}"),
    re.compile("sk" + r"-[A-Za-z0-9]{20,}"),
    re.compile("BEGIN " + "PRIVATE KEY"),
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_FILES = ("model.safetensors", "config.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_checkpoint_export_manifest(
    checkpoint_dir: Path,
    *,
    policy_type: str,
    expected_weights_sha256: str | None = None,
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    if policy_type not in ("act", "diffusion"):
        raise ValueError(f"Unsupported policy_type {policy_type!r}; expected 'act' or 'diffusion'")
    ckpt = checkpoint_dir.expanduser().resolve()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")
    for req in _REQUIRED_FILES:
        if not (ckpt / req).is_file():
            raise ValueError(f"Checkpoint missing required file: {req}")

    if expected_weights_sha256 is not None:
        exp = expected_weights_sha256.strip().lower()
        if not _HEX64.match(exp):
            raise ValueError(f"--expected-weights-sha256 must be 64-hex lowercase, got {expected_weights_sha256!r}")
    else:
        exp = None

    files: list[dict[str, Any]] = []
    weights_sha: str | None = None
    for fp in sorted(p for p in ckpt.rglob("*") if p.is_file()):
        rel = fp.relative_to(ckpt).as_posix()
        digest = _sha256_file(fp)
        size = fp.stat().st_size
        if rel == "model.safetensors":
            weights_sha = digest
        if fp.suffix in (".json", ".txt", ".yaml", ".yml", ".md"):
            text = fp.read_text(encoding="utf-8", errors="replace")
            for pat in _FORBIDDEN_TEXT_RES:
                m = pat.search(text)
                if m:
                    raise ValueError(f"Forbidden path/secret pattern matched in {rel}: {m.group(0)!r}")
        files.append({"path_rel": rel, "bytes": int(size), "sha256": digest})

    assert weights_sha is not None
    if exp is not None and weights_sha != exp:
        raise ValueError(f"model.safetensors SHA-256 mismatch: actual={weights_sha} != expected={exp}")

    manifest = {
        "schema_version": "so101_checkpoint_export_manifest_v1",
        "policy_type": policy_type,
        "checkpoint_id": checkpoint_id or ckpt.name,
        "weights_sha256": weights_sha,
        "file_count": len(files),
        "total_bytes": sum(int(f["bytes"]) for f in files),
        "files": files,
        "uploaded": False,
        "owner_publication_required": True,
        "gpu_touched": False,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy-type", choices=("act", "diffusion"), required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out-manifest", type=Path, required=True)
    p.add_argument("--expected-weights-sha256", default=None)
    p.add_argument("--checkpoint-id", default=None)
    args = p.parse_args(argv)

    if args.out_manifest.exists():
        print(json.dumps({"ok": False, "error": f"--out-manifest already exists: {args.out_manifest}"}), file=sys.stderr)
        return 4
    try:
        manifest = build_checkpoint_export_manifest(
            args.checkpoint_dir,
            policy_type=args.policy_type,
            expected_weights_sha256=args.expected_weights_sha256,
            checkpoint_id=args.checkpoint_id,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 4
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    print(json.dumps({"ok": True, "out_manifest": str(args.out_manifest), "weights_sha256": manifest["weights_sha256"], "manifest_sha256": manifest["manifest_sha256"], "file_count": manifest["file_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
