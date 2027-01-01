#!/usr/bin/env python3
"""Pre-publication CPU audit: LICENSE, assets, secrets/hygiene, git history, HF cards & root-relative import."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_HEAD_PATTERNS = (
    ("abs_user_home", re.compile(r"/home/[A-Za-z0-9_.-]+/(?:robotics|Nova-" + r"Workspace)")),
    ("gh_token", re.compile("ghp" + r"_[A-Za-z0-9]{20,}")),
    ("hf_token", re.compile("hf" + r"_[A-Za-z0-9]{20,}")),
    ("api_key", re.compile("sk" + r"-[A-Za-z0-9]{20,}")),
    ("private_key", re.compile("BEGIN " + "PRIVATE KEY")),
    ("sibling_newton_mod", re.compile(r"\b" + "so101_" + r"newton_lab\b")),
    ("sibling_foundation", re.compile(r"\b" + "so101_" + r"foundation\b")),
    ("sibling_lm", re.compile(r"\b" + "so101-" + r"learned-manipulation\b")),
    ("sibling_sg", re.compile(r"\b" + "so101-" + r"schedulegen\b")),
    ("sibling_newton_repo", re.compile(r"\b" + "so101-" + r"newton-lab31\b")),
    ("internal_migration_dir", re.compile(r"\b" + "migration_" + r"m16\b")),
)
_TEXT_SUFFIXES = (".py", ".json", ".txt", ".md", ".toml", ".usda", ".yml", ".yaml")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def _iter_scannable_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for folder in ("src", "scripts", "configs", "manifests", "results", "docs", "tests", "examples"):
        base = root / folder
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts:
                continue
            if fp.suffix in _TEXT_SUFFIXES:
                files.append(fp)
    for top in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "PUBLICATION_CHECKLIST.md", "pyproject.toml", ".gitignore"):
        fp = root / top
        if fp.is_file():
            files.append(fp)
    return files


def is_exact_external_cosmos_provenance(rel: Path, content: str, match_text: str) -> bool:
    """Only the six source-relative module path keys in the sealed Cosmos recipe.

    They identify separately supplied external native sources, not bundled imports.
    The complete exact config digest prevents broad exceptions or changed manifests.
    All other hygiene labels and all source files remain subject to the scan.
    """
    if rel.as_posix() != "configs/cosmos_rank32_clean100.json" or match_text != "so101_" + "newton_lab":
        return False
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != "dd7c8656dd35e6bc814afb6ea112e22db36bcc946f1626d0eab6fa02e8de2c89":
        return False
    doc = json.loads(content)
    paths = [k for k in doc["external_native_sources"] if match_text in k]
    return len(paths) == content.count(match_text) == 6 and all(k.startswith("src/" + match_text + "/") and _HEX64.fullmatch(doc["external_native_sources"][k]) for k in paths)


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


def run_audit(root: Path | None = None) -> dict[str, Any]:
    r = REPO_ROOT if root is None else Path(root).resolve()
    root_license_files = [name for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING") if (r / name).is_file()]
    root_license_present = bool(root_license_files)

    usd_files = sorted(
        p.relative_to(r).as_posix()
        for p in r.rglob("*")
        if p.is_file() and not _is_excluded_release_path(p.relative_to(r)) and p.suffix in (".usd", ".usda", ".usdc")
    )
    assets_ok = usd_files == ["assets/hex_prism.usda"]
    hex_p = r / "assets/hex_prism.usda"
    hex_sha_ok = hex_p.is_file() and _sha256_file(hex_p) == "3487c8d3bd0831167b170212784f3172985dc403edacd276c1c0c7cfaa6de2ba"
    hex_no_omnipbr = hex_p.is_file() and ("OmniPBR.mdl" not in hex_p.read_text(encoding="utf-8"))
    stl_p = r / "assets/camera_mount/SO-ARM101_camera_wrist_mount.stl"
    stl_sha_ok = stl_p.is_file() and _sha256_file(stl_p) == "e17a626158951ac8cdf8d960962c1a3c8bf23b64635a02f88b62016fe895cef8"
    stl_lic_ok = (r / "assets/camera_mount/LICENSE").is_file()

    oversized = sorted(
        p.relative_to(r).as_posix()
        for p in r.rglob("*")
        if p.is_file() and not _is_excluded_release_path(p.relative_to(r)) and p.stat().st_size > 1_048_576
    )

    # Exclude self and test_isolation_and_hygiene.py (which hold the literal regex definitions).
    skip_scan = {
        Path("scripts/audit_release_readiness.py"),
        Path("tests/test_isolation_and_hygiene.py"),
    }
    hygiene_hits: list[str] = []
    for fp in _iter_scannable_files(r):
        rel = fp.relative_to(r)
        if rel in skip_scan:
            continue
        content = fp.read_text(encoding="utf-8")
        for label, pat in _FORBIDDEN_HEAD_PATTERNS:
            for match in pat.finditer(content):
                if label == "sibling_newton_mod" and is_exact_external_cosmos_provenance(rel, content, match.group(0)):
                    continue
                hygiene_hits.append(f"{rel.as_posix()}: {label} -> {match.group(0)!r}")

    # Staged HF cards & publish manifest SHA cross-check
    hf_ok = True
    hf_errors: list[str] = []
    pm_path = r / "docs/hf_cards/PUBLISH_MANIFEST_TEMPLATE.json"
    if pm_path.is_file():
        pm = json.loads(pm_path.read_text(encoding="utf-8"))
        if pm.get("published") is not False:
            hf_ok = False
            hf_errors.append("PUBLISH_MANIFEST_TEMPLATE.json published must be false")
        if pm.get("owner_upload_required") is not True:
            hf_ok = False
            hf_errors.append("PUBLISH_MANIFEST_TEMPLATE.json owner_upload_required must be true")
        ds_sha_p = r / "manifests/clean100_sha256_manifest.json"
        if ds_sha_p.is_file() and _sha256_file(ds_sha_p) != pm["dataset"]["sha256_manifest_sha256"]:
            hf_ok = False
            hf_errors.append("clean100 sha256_manifest digest mismatch")
        diff_p = r / "results/diffusion_clean100_verified.json"
        if diff_p.is_file():
            diff = json.loads(diff_p.read_text(encoding="utf-8"))
            d28 = next((row for row in diff["evaluation"]["locked40"] if row["checkpoint_id"] == "diffusion_028000_ema"), None)
            m_diff = next((m for m in pm["models"] if m["model_id"] == "diffusion_028000_ema"), None)
            if not d28 or not m_diff or d28["ema_model_sha256"] != m_diff["ema_model_sha256"]:
                hf_ok = False
                hf_errors.append("Diffusion 28K EMA SHA mismatch against results/diffusion_clean100_verified.json")
        act_p = r / "docs/reference_evidence/act_adaptive_1792k_locked40_verified.json"
        if act_p.is_file():
            act = json.loads(act_p.read_text(encoding="utf-8"))
            m_act = next((m for m in pm["models"] if m["model_id"] == "act_adaptive_v2_d1792000_u018667_ema"), None)
            if not m_act or act["provenance_sha256"]["ema_model_safetensors_sha256"] != m_act["ema_model_sha256"]:
                hf_ok = False
                hf_errors.append("ACT Adaptive 1.792M EMA SHA mismatch")
        allowed_hf_urls = {
            "https://huggingface.co/datasets/rynem8/so101-newton-assets",
            "https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12",
            "https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12",
            "https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema",
            "https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema",
            "https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema/blob/main/LICENSE",
            "https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema",
            "https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema",
            "https://huggingface.co/rynem8/so101-newton-act-clean100-ema",
            "https://huggingface.co/rynem8/so101-newton-act-clean100-ema/blob/main/LICENSE",
            # Upstream provenance and public ecosystem precedent citations (ResNet-18 lineage)
            "https://huggingface.co/timm/resnet18.tv_in1k",
            "https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human",
            "https://huggingface.co/armnet/busybox_push_green_button_diffusion_h16_ddim",
        }
        import re as _re
        for rel_card in (
            "docs/hf_cards/DATASET_CARD_clean100.md",
            "docs/hf_cards/MODEL_CARD_diffusion_28k_ema.md",
            "docs/hf_cards/MODEL_CARD_act_adaptive_1792k_ema.md",
        ):
            cp = r / rel_card
            if not cp.is_file():
                hf_ok = False
                hf_errors.append(f"Missing HF card: {rel_card}")
            else:
                ct = cp.read_text(encoding="utf-8")
                for url in _re.findall(r"https://huggingface\.co/[^\s)\]`>\"']+", ct):
                    clean_url = url.rstrip(".,;")
                    if "-private-stage" in clean_url or clean_url not in allowed_hf_urls:
                        hf_ok = False
                        hf_errors.append(f"Unapproved huggingface.co URL found in {rel_card}: {clean_url}")
    else:
        hf_ok = False
        hf_errors.append("Missing docs/hf_cards/PUBLISH_MANIFEST_TEMPLATE.json")

    # Root-relative package import check
    import_ok = False
    import_err = None
    try:
        from bimanual_so101.core.paths import build_safe_subprocess_env

        proc = subprocess.run(
            [sys.executable, "-c", "import bimanual_so101, pathlib; print(pathlib.Path(bimanual_so101.__file__).resolve())"],
            cwd=str(r),
            env=build_safe_subprocess_env({"PYTHONPATH": str(r / "src"), "CUDA_VISIBLE_DEVICES": ""}),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and Path(proc.stdout.strip()).is_relative_to((r / "src").resolve()):
            import_ok = True
        else:
            import_err = (proc.stdout + proc.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        import_err = str(exc)

    # Optional git history warning (never rewrites history)
    history_warning: dict[str, Any] = {"git_present": (r / ".git").exists(), "legacy_abs_path_commits_detected": 0}
    if history_warning["git_present"]:
        gp = subprocess.run(
            ["git", "log", "--all", "-G", "/home/[a-zA-Z0-9_.-]+/" + "robotics", "--format=%h"],
            cwd=str(r),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if gp.returncode == 0:
            commits = [ln.strip() for ln in gp.stdout.splitlines() if ln.strip()]
            history_warning["legacy_abs_path_commits_detected"] = len(set(commits))
            history_warning["note"] = "Informational only; inherited v1 history intentionally preserved without rewrite."

    hard_checks_ok = (
        assets_ok
        and hex_sha_ok
        and hex_no_omnipbr
        and stl_sha_ok
        and stl_lic_ok
        and not oversized
        and not hygiene_hits
        and hf_ok
        and import_ok
    )
    owner_hold_gates: list[str] = []
    owner_hold_gates.append("HOLD_OWNER_PUBLICATION_NOT_APPROVED: a source license does not authorize public visibility or upload")
    owner_hold_gates.append("HOLD_EXTERNAL_REDISTRIBUTION_RIGHTS: asset, dataset, model and external setup rights/validation require separate review")
    if not root_license_present:
        owner_hold_gates.append("HOLD_OWNER_LICENSE_REQUIRED: no root LICENSE file (owner must choose Apache-2.0/MIT/etc.)")
    if history_warning["legacy_abs_path_commits_detected"] > 0:
        owner_hold_gates.append(f"REVIEW_GIT_HISTORY: {history_warning['legacy_abs_path_commits_detected']} historical commit(s) reference legacy absolute paths")

    return {
        "schema_version": "so101_release_readiness_audit_v1",
        "hard_checks_ok": hard_checks_ok,
        "source_hygiene_and_license_gate_ok": bool(hard_checks_ok and root_license_present),
        "ready_for_public_push": False,  # This private draft has no publication approval.
        "owner_publication_approved": False,
        "root_license_present": root_license_present,
        "root_license_files": root_license_files,
        "assets_check": {
            "ok": bool(assets_ok and hex_sha_ok and hex_no_omnipbr and stl_sha_ok and stl_lic_ok),
            "usd_files": usd_files,
            "hex_prism_sha_ok": hex_sha_ok,
            "hex_prism_no_omnipbr": hex_no_omnipbr,
            "camera_mount_stl_sha_ok": stl_sha_ok,
            "camera_mount_license_present": stl_lic_ok,
        },
        "oversized_files": oversized,
        "hygiene_violation_count": len(hygiene_hits),
        "hygiene_violations": hygiene_hits[:30],
        "hf_cards_check": {"ok": hf_ok, "errors": hf_errors},
        "root_relative_import_check": {"ok": import_ok, "error": import_err},
        "git_history_check": history_warning,
        "owner_hold_gates": owner_hold_gates,
        "gpu_touched": False,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="Emit JSON report.")
    p.add_argument("--require-public-ready", action="store_true", help="Exit nonzero if any owner HOLD gate remains open.")
    args = p.parse_args(argv)
    rep = run_audit()
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"Release Readiness Hard Checks: {'PASS' if rep['hard_checks_ok'] else 'FAIL'}")
        print(f"  ready_for_public_push={rep['ready_for_public_push']} | hygiene_violations={rep['hygiene_violation_count']} | usd_files={rep['assets_check']['usd_files']}")
        for g in rep["owner_hold_gates"]:
            print(f"  ! {g}")
    if not rep["hard_checks_ok"]:
        return 1
    if args.require_public_ready and not rep["ready_for_public_push"]:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
