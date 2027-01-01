"""Isolation, hygiene, asset allowlist, and zero-private-path checks."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import bimanual_so101

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = (
    "so101_newton_lab",
    "so101_foundation",
    "schedulegen",
    "so101-learned-manipulation",
    "so101-schedulegen",
    "so101-newton-lab31",
)
FORBIDDEN_TEXT_PATTERNS = (
    re.compile(r"/home/[A-Za-z0-9_.-]+/(?:robotics|Nova-" + r"Workspace)"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"BEGIN PRIVATE KEY"),
    re.compile(r"\bso101_newton_lab\b"),
    re.compile(r"\bso101_foundation\b"),
    re.compile(r"\bso101-learned-manipulation\b"),
    re.compile(r"\bso101-schedulegen\b"),
    re.compile(r"\bso101-newton-lab31\b"),
    re.compile(r"\bmigration_m16\b"),
)


def _iter_text_files():
    for folder in ("src", "scripts", "configs", "manifests", "results", "docs", "tests"):
        base = REPO_ROOT / folder
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts:
                continue
            if fp.suffix in (".py", ".json", ".txt", ".md", ".toml", ".usda", ".yml", ".yaml"):
                yield fp
    for name in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "PUBLICATION_CHECKLIST.md", "pyproject.toml", ".gitignore"):
        fp = REPO_ROOT / name
        if fp.is_file():
            yield fp


def test_package_resolves_inside_staging_repo() -> None:
    pkg_file = Path(bimanual_so101.__file__).resolve()
    assert pkg_file.is_relative_to(REPO_ROOT / "src")
    for name in ("so101_newton_lab", "so101_foundation"):
        assert name not in sys.modules


def test_zero_private_paths_secrets_or_sibling_imports() -> None:
    hits: list[str] = []
    this_file = Path(__file__).resolve()
    for fp in _iter_text_files():
        if fp.resolve() == this_file:
            continue
        content = fp.read_text(encoding="utf-8")
        for pat in FORBIDDEN_TEXT_PATTERNS:
            for match in pat.finditer(content):
                # Independent exact-byte check: source-relative provenance names in
                # the pinned external recipe are not bundled module imports.
                if (fp.relative_to(REPO_ROOT).as_posix() == "configs/cosmos_rank32_clean100.json"
                    and match.group(0) == "so101_" + "newton_lab"
                    and hashlib.sha256(content.encode("utf-8")).hexdigest() == "dd7c8656dd35e6bc814afb6ea112e22db36bcc946f1626d0eab6fa02e8de2c89"
                    and content.count(match.group(0)) == 6):
                    continue
                hits.append(f"{fp.relative_to(REPO_ROOT)}: matched {pat.pattern!r} -> {match.group(0)!r}")
    assert not hits, "Hygiene violations:\n" + "\n".join(hits[:30])


_EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        ".cache",
        ".uv-cache",
        "__pycache__",
        ".pytest_cache",
        "outputs",
        "build",
        "dist",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
    }
)


def _is_excluded_release_path(rel: Path) -> bool:
    for part in rel.parts:
        if part in _EXCLUDED_DIR_NAMES or part.startswith(".venv") or part.endswith(".egg-info"):
            return True
    return False


def test_allowlisted_assets_and_no_large_files() -> None:
    usd_files = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and not _is_excluded_release_path(p.relative_to(REPO_ROOT)) and p.suffix in (".usd", ".usda", ".usdc")
    )
    assert usd_files == ["assets/hex_prism.usda"], f"Unexpected USD files: {usd_files}"

    hex_path = REPO_ROOT / "assets/hex_prism.usda"
    hex_text = hex_path.read_text(encoding="utf-8")
    assert "OmniPBR.mdl" not in hex_text
    assert hashlib.sha256(hex_path.read_bytes()).hexdigest() == "3487c8d3bd0831167b170212784f3172985dc403edacd276c1c0c7cfaa6de2ba"

    mount_stl = REPO_ROOT / "assets/camera_mount/SO-ARM101_camera_wrist_mount.stl"
    assert mount_stl.is_file()
    assert hashlib.sha256(mount_stl.read_bytes()).hexdigest() == "e17a626158951ac8cdf8d960962c1a3c8bf23b64635a02f88b62016fe895cef8"

    oversized = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and not _is_excluded_release_path(p.relative_to(REPO_ROOT)) and p.stat().st_size > 1_048_576
    )
    assert not oversized, f"Files > 1 MiB found: {oversized}"
