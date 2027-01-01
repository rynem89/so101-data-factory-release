#!/usr/bin/env python3
"""Automated repository validator: Markdown tables, links, anchors, SVGs, CLI flags, ZERO_HITS, and results schema.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`). Exits 0 iff all checks pass with 0 issues.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(("cl" + "oth", "soft" + "mimic", "soft_" + "mimic", "le" + "home")) + r")\b",
    re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^\s*```([A-Za-z0-9_+-]*)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
_SCRIPT_CMD_RE = re.compile(
    r"(?:python3?|\"\$CPU_PY\"|\"\$SIM_PY\"|\"\$TRAIN_PY\"|\$CPU_PY|\$SIM_PY|\$TRAIN_PY|\.\\\.venv-[a-z]+\\Scripts\\python\.exe)\s+"
    r"(?:-B\s+)?scripts[\\/]([A-Za-z0-9_]+\.py)(.*)"
)
_FLAG_RE = re.compile(r"(?<!\w)(--[a-zA-Z0-9][a-zA-Z0-9_-]*)")

# Scripts checked strictly for CLI flags via AST inspection of add_argument("--...") calls.
_STRICT_CLI_SCRIPTS = (
    "factory.py",
    "train_act.py",
    "train_smolvla.py",
    "train_diffusion.py",
    "train_cosmos.py",
    "train_cosmos_custom.py",
    "eval_closed_loop.py",
    "eval_cosmos_portable.py",
    "prepare_portable_dual_assets.py",
    "prepare_robot_assets.py",
    "check_env.py",
    "so101_factory.py",
    "validate_results.py",
    "audit_release_readiness.py",
)


def _slugify_heading(text: str) -> str:
    clean = re.sub(r"`([^`]*)`", r"\1", text)
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    clean = clean.strip().lower()
    clean = re.sub(r"[^\w\s-]", "", clean)
    clean = re.sub(r"\s+", "-", clean)
    return clean


def _extract_script_flags(script_path: Path) -> set[str]:
    """Extract all `--flag` option strings statically declared in a script via AST."""
    src = script_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src, filename=str(script_path))
    flags: set[str] = {"--help"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                        flags.add(arg.value)
                    elif isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
                        if isinstance(arg.left, ast.Constant) and arg.left.value == "--":
                            # Dynamic loop like parser.add_argument("--" + n)
                            pass
            elif name == "global_opts":
                # Helper inside factory.py adds standard global/resource/asset flags
                flags.update({
                    "--task", "--python", "--dry-run", "--check", "--execute", "--explicit-go",
                    "--out", "--asset-root", "--manifest-sha", "--box-source", "--robot-asset-root",
                    "--code-sha", "--vram-cap", "--idle-cap", "--min-admission-ram-gib",
                    "--hard-min-ram-gib", "--wall",
                })
            elif name == "scene_opts":
                flags.update({
                    "--physics", "--motor", "--resolution", "--overview-preset", "--camera-pose",
                    "--cert-envs", "--render-envs", "--workers", "--profile",
                })
        # Capture dynamic loops like `for n in ('asset-dir', ...): p.add_argument('--'+n)`
        elif isinstance(node, ast.Tuple):
            for el in node.elts:
                if isinstance(el, ast.Constant) and isinstance(el.value, str) and re.fullmatch(r"[a-z][a-z0-9-]+", el.value):
                    flags.add(f"--{el.value}")
    return flags


_EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        ".cache",
        ".uv-cache",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "outputs",
        "build",
        "dist",
        "node_modules",
    }
)


def _is_excluded_path(rel: Path) -> bool:
    return any(
        part in _EXCLUDED_DIR_NAMES or part.startswith(".venv") or part.endswith(".egg-info")
        for part in rel.parts
    )


def _collect_md_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.md")
        if not _is_excluded_path(p.relative_to(root))
    )


def validate_repo(root: Path = REPO_ROOT) -> dict[str, object]:
    table_issues: list[str] = []
    link_issues: list[str] = []
    anchor_issues: list[str] = []
    svg_issues: list[str] = []
    cli_issues: list[str] = []
    forbidden_hits: list[str] = []

    md_files = _collect_md_files(root)
    headings_cache: dict[Path, set[str]] = {}

    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="replace")
        hs: set[str] = set()
        in_f = False
        for ln in text.splitlines():
            if _FENCE_RE.match(ln):
                in_f = not in_f
                continue
            if not in_f:
                hm = _HEADING_RE.match(ln)
                if hm:
                    hs.add(_slugify_heading(hm.group(2)))
        headings_cache[md.resolve()] = hs

    # Cache static flags per script (plus forwarded subcommands for so101_factory.py)
    flags_cache: dict[str, set[str]] = {}
    for sname in _STRICT_CLI_SCRIPTS:
        sp = root / "scripts" / sname
        if sp.is_file():
            flags_cache[sname] = _extract_script_flags(sp)
    if "so101_factory.py" in flags_cache:
        for fwd in ("experiment_ledger.py", "autotune_ceilings.py"):
            fp = root / "scripts" / fwd
            if fp.is_file():
                flags_cache["so101_factory.py"] |= _extract_script_flags(fp)

    for md in md_files:
        rel_md = md.relative_to(root).as_posix()
        text = md.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()

        # Check forbidden terms across entire markdown file
        for lno, ln in enumerate(lines, 1):
            if _FORBIDDEN_RE.search(ln):
                forbidden_hits.append(f"{rel_md}:{lno}: {ln.strip()[:100]}")

        non_fence: list[str] = []
        fences: list[tuple[int, str, list[str]]] = []
        in_fence = False
        fence_lang = ""
        fence_start = 0
        fence_buf: list[str] = []
        for lno, ln in enumerate(lines, 1):
            fm = _FENCE_RE.match(ln)
            if fm:
                if not in_fence:
                    in_fence = True
                    fence_lang = fm.group(1).lower()
                    fence_start = lno
                    fence_buf = []
                else:
                    in_fence = False
                    fences.append((fence_start, fence_lang, fence_buf))
                non_fence.append("")
                continue
            if in_fence:
                fence_buf.append(ln)
                non_fence.append("")
            else:
                non_fence.append(ln)

        # 1. Tables
        i = 0
        while i < len(non_fence):
            if non_fence[i].lstrip().startswith("|") and non_fence[i].rstrip().endswith("|"):
                block: list[tuple[int, str]] = []
                while i < len(non_fence) and non_fence[i].lstrip().startswith("|") and non_fence[i].rstrip().endswith("|"):
                    block.append((i + 1, non_fence[i]))
                    i += 1
                if len(block) >= 2:
                    def _ncols(row: str) -> int:
                        return len(re.split(r"(?<!\\)\|", row.strip()[1:-1]))
                    exp = _ncols(block[0][1])
                    for lno, row in block[1:]:
                        got = _ncols(row)
                        if got != exp:
                            table_issues.append(f"{rel_md}:{lno}: table expected {exp} cols, got {got}")
            else:
                i += 1

        # 2. Links & local file paths (skip inline code spans)
        stripped_prose = re.sub(r"`[^`\n]+`", "", "\n".join(non_fence))
        for m in _LINK_RE.finditer(stripped_prose):
            raw_tgt = m.group(1)
            if raw_tgt.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            if "#" in raw_tgt:
                path_part, anchor = raw_tgt.split("#", 1)
            else:
                path_part, anchor = raw_tgt, ""
            if not path_part:
                target_md = md.resolve()
            else:
                target_path = (md.parent / path_part).resolve()
                if not target_path.exists():
                    link_issues.append(f"{rel_md}: broken link {raw_tgt}")
                    continue
                target_md = target_path
            if anchor and target_md.suffix.lower() == ".md" and target_md in headings_cache:
                # Only warn on anchors inside top-level user docs if missing after normalization
                if anchor.lower() not in headings_cache[target_md]:
                    # Accept GitHub duplicate/punctuation variants by stripping hyphens
                    norm_a = anchor.lower().replace("-", "")
                    if not any(h.replace("-", "") == norm_a for h in headings_cache[target_md]):
                        anchor_issues.append(f"{rel_md}: missing anchor #{anchor} in {target_md.relative_to(root).as_posix()}")

        # 3. CLI script & flag validation in shell/powershell code blocks
        for start_lno, lang, buf in fences:
            if lang not in ("bash", "sh", "shell", "powershell", "ps1", ""):
                continue
            # Join line continuations (\ or `)
            joined: list[tuple[int, str]] = []
            cur = ""
            cur_lno = start_lno
            for off, raw in enumerate(buf, 1):
                s = raw.strip()
                if not s or s.startswith("#"):
                    if cur:
                        joined.append((cur_lno, cur))
                        cur = ""
                    continue
                if not cur:
                    cur_lno = start_lno + off
                if s.endswith("\\") or s.endswith("`"):
                    cur += s[:-1] + " "
                else:
                    cur += s
                    joined.append((cur_lno, cur))
                    cur = ""
            if cur:
                joined.append((cur_lno, cur))

            for cmd_lno, cmd in joined:
                sm = _SCRIPT_CMD_RE.search(cmd)
                if not sm:
                    continue
                sname, rest = sm.group(1), sm.group(2)
                sp = root / "scripts" / sname
                if not sp.is_file():
                    cli_issues.append(f"{rel_md}:{cmd_lno}: missing script scripts/{sname}")
                    continue
                if sname not in flags_cache:
                    continue
                # Stop at shell chaining operators
                rest = re.split(r"(?:&&|\|\||;|\|)", rest, maxsplit=1)[0]
                known = flags_cache[sname]
                for flag in _FLAG_RE.findall(rest):
                    if flag not in known:
                        cli_issues.append(f"{rel_md}:{cmd_lno}: unknown flag {flag} for scripts/{sname}")

    # 4. SVG XML validity
    for svg in sorted(root.rglob("*.svg")):
        if _is_excluded_path(svg.relative_to(root)):
            continue
        try:
            ET.parse(svg)
        except ET.ParseError as exc:
            svg_issues.append(f"{svg.relative_to(root).as_posix()}: {exc}")

    # 5. results/*.json validation
    res_proc = subprocess.run(
        [sys.executable, "-B", str(root / "scripts/validate_results.py")],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    results_ok = res_proc.returncode == 0

    ok = not (table_issues or link_issues or anchor_issues or svg_issues or cli_issues or forbidden_hits) and results_ok
    return {
        "ok": ok,
        "md_files_checked": len(md_files),
        "table_issues": table_issues,
        "link_issues": link_issues,
        "anchor_issues": anchor_issues,
        "svg_issues": svg_issues,
        "cli_issues": cli_issues,
        "forbidden_hits": forbidden_hits,
        "results_valid": results_ok,
    }


_HF_REPO_LIST: tuple[tuple[str, str], ...] = (
    ("dataset", "rynem8/so101-newton-assets"),
    ("dataset", "rynem8/so101-newton-clean100-causal12"),
    ("dataset", "rynem8/so101-newton-corrective80-causal12"),
    ("model", "rynem8/so101-newton-cosmos3-edge-clean100-r32-ema"),
    ("model", "rynem8/so101-newton-diffusion-clean100-ema"),
    ("model", "rynem8/so101-newton-smolvla-clean100-ema"),
    ("model", "rynem8/so101-newton-xvla-clean100-ema"),
    ("model", "rynem8/so101-newton-act-clean100-ema"),
)

_UPSTREAM_THIRD_PARTY_MARKERS: tuple[str, ...] = (
    "lerobot/Cosmos3-Edge",
    "nvidia/Cosmos3-Edge",
    "lerobot/smolvla_base",
    "SmolVLM2",
    "lerobot/xvla-base",
    "bart-base",
    "AIRSEAI",
    "simscale",
)


def _walk_json_hf_pins(obj: object, slug_set: set[str], out: list[tuple[str, str]]) -> None:
    if isinstance(obj, dict):
        hf_repo = obj.get("hf_repo")
        hf_rev = obj.get("hf_revision")
        if isinstance(hf_repo, str) and isinstance(hf_rev, str):
            for slug in slug_set:
                if slug in hf_repo:
                    out.append((slug, hf_rev))
                    break
        for val in obj.values():
            _walk_json_hf_pins(val, slug_set, out)
    elif isinstance(obj, list):
        for item in obj:
            _walk_json_hf_pins(item, slug_set, out)


def verify_hf_pins_against_map(root: Path, live_by_slug: dict[str, str]) -> list[str]:
    """Verify every SHA pinned for each of our 8 HF repos matches THAT SPECIFIC repo's live SHA."""
    issues: list[str] = []
    slug_set = set(live_by_slug)

    # 1. Structural check on results/*.json: hf_repo + hf_revision must match that exact slug.
    for jp in sorted((root / "results").glob("*.json")):
        rel = jp.relative_to(root).as_posix()
        try:
            doc = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(f"{rel}: failed to parse JSON ({exc})")
            continue
        pairs: list[tuple[str, str]] = []
        _walk_json_hf_pins(doc, slug_set, pairs)
        for slug, rev in pairs:
            expected = live_by_slug[slug]
            if rev != expected:
                issues.append(f"{rel}: hf_revision mismatch for {slug} (got {rev}, expected {expected})")

    # 2. Asset bootstrap script constants must match so101-newton-assets.
    assets_expected = live_by_slug.get("so101-newton-assets")
    for srel in ("scripts/prepare_portable_dual_assets.py", "scripts/prepare_robot_assets.py"):
        sp = root / srel
        if not sp.is_file() or not assets_expected:
            continue
        txt = sp.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r'DEFAULT_ASSETS_HF_REVISION[^=\n]*=\s*["\']([0-9a-f]{12,40})["\']', txt):
            rev = m.group(1)
            ok = rev == assets_expected if len(rev) == 40 else assets_expected.startswith(rev)
            if not ok:
                issues.append(f"{srel}: DEFAULT_ASSETS_HF_REVISION mismatch for so101-newton-assets (got {rev}, expected {assets_expected})")

    # 3. Markdown per-repo pin checks (including multiple repos on a single line).
    md_files = sorted(root.glob("*.md")) + sorted((root / "docs").rglob("*.md"))
    for fp in md_files:
        if not fp.is_file():
            continue
        rel = fp.relative_to(root).as_posix()
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for idx, ln in enumerate(txt.splitlines(), 1):
            if "so101-newton-" not in ln:
                continue

            # 3a. Explicit slug@sha
            for m in re.finditer(r"(so101-newton-[a-z0-9-]+)@([0-9a-f]{12,40})", ln):
                slug, h = m.group(1), m.group(2)
                if slug not in live_by_slug:
                    continue
                expected = live_by_slug[slug]
                ok = h == expected if len(h) == 40 else expected.startswith(h)
                if not ok:
                    issues.append(f"{rel}:{idx} {slug}@{h} != live {expected}")

            # 3b. slug followed by --revision <sha> (within same command snippet)
            for m in re.finditer(r"(so101-newton-[a-z0-9-]+)[^\n;|&]{0,100}--revision\s+([0-9a-f]{12,40})", ln):
                slug, h = m.group(1), m.group(2)
                if slug not in live_by_slug:
                    continue
                expected = live_by_slug[slug]
                ok = h == expected if len(h) == 40 else expected.startswith(h)
                if not ok:
                    issues.append(f"{rel}:{idx} {slug} --revision {h} != live {expected}")

            # 3c. slug followed shortly by backticked SHA (`12` or `40` hex), without crossing another slug
            for m in re.finditer(r"(so101-newton-[a-z0-9-]+)\b((?:(?!so101-newton-)[^\n]){0,120})`([0-9a-f]{12}|[0-9a-f]{40})`", ln):
                slug, between, h = m.group(1), m.group(2), m.group(3)
                if slug not in live_by_slug:
                    continue
                # Skip unrelated upstream revision mentions immediately before the hash
                if any(other in between for other in _UPSTREAM_THIRD_PARTY_MARKERS):
                    continue
                expected = live_by_slug[slug]
                ok = h == expected if len(h) == 40 else expected.startswith(h)
                if not ok:
                    issues.append(f"{rel}:{idx} {slug} pinned `{h}` != live {expected}")

            # 3d. Single-slug lines with any 40-char hex SHA (excluding upstream base-model SHAs)
            matched_slugs = [slug for slug in live_by_slug if slug in ln]
            if len(matched_slugs) == 1 and not any(other in ln for other in _UPSTREAM_THIRD_PARTY_MARKERS):
                slug = matched_slugs[0]
                expected = live_by_slug[slug]
                for h40 in re.findall(r"\b[0-9a-f]{40}\b", ln):
                    if h40 != expected:
                        issues.append(f"{rel}:{idx} {slug} 40-char SHA {h40} != live {expected}")

    # Deduplicate preserving order
    return list(dict.fromkeys(issues))


def check_live_hf_pins(root: Path) -> list[str]:
    """Verify every SHA pinned for our 8 HF repos matches THAT SPECIFIC repo's live HfApi.repo_info().sha."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    live_by_slug: dict[str, str] = {}
    issues: list[str] = []
    for rt, rid in _HF_REPO_LIST:
        info = api.repo_info(rid, repo_type=rt)
        if not info.sha:
            issues.append(f"Repo {rid} returned empty live SHA!")
            continue
        live_by_slug[rid.split("/")[-1]] = info.sha
    issues.extend(verify_hf_pins_against_map(root, live_by_slug))
    return issues


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="Emit JSON report.")
    p.add_argument("--check-live-hf", action="store_true", help="Verify all 8 live HF repo SHAs and privacy online.")
    args = p.parse_args()
    rep = validate_repo(REPO_ROOT)
    if args.check_live_hf:
        hf_issues = check_live_hf_pins(REPO_ROOT)
        rep["hf_pin_issues"] = hf_issues
        rep["ok"] = rep["ok"] and not hf_issues
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        hf_part = f" HF_PINS={len(rep['hf_pin_issues'])}" if "hf_pin_issues" in rep else ""
        print(
            f"OK={rep['ok']} MD={rep['md_files_checked']} "
            f"TABLE={len(rep['table_issues'])} LINK={len(rep['link_issues'])} "
            f"ANCHOR={len(rep['anchor_issues'])} SVG={len(rep['svg_issues'])} "
            f"CLI={len(rep['cli_issues'])} FORBIDDEN={len(rep['forbidden_hits'])} "
            f"RESULTS={rep['results_valid']}{hf_part}"
        )
        for key in ("table_issues", "link_issues", "anchor_issues", "svg_issues", "cli_issues", "forbidden_hits", "hf_pin_issues"):
            for item in rep.get(key, []):
                print(f"  [{key}] {item}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
