#!/usr/bin/env python3
"""Unified CLI entry point for the 4-rigid-task SO-101 Data Factory.

Workflow stages (all print a dry-run JSON plan by default — zero GPU touched):
  1. ``view``     — Static scene & 4-camera inspector (no physics steps).
  2. ``expert``   — Plan, physically certify (60 Hz OVPhysX), and render 1 demo at any seed.
  3. ``generate`` — Multiply clean ScheduleGen demos across randomized seeds (headless).
  4. ``export``   — Convert accepted demos into LeRobot v3 Parquet + 3× MP4 + manifest.
  5. ``train``    — Launch ACT, Diffusion, or Cosmos3-Edge training on exported data.
  6. ``evaluate`` — Run guarded closed-loop ``dev4`` / ``dev8`` / ``locked40`` benchmarks.
  7. ``studio``   — Launch the read-only Eval Studio v3 web dashboard (no Node.js needed).

Safety invariants: ``--execute`` always requires ``--explicit-go`` so live GPU launches
cannot happen accidentally, and fresh ``--out`` directories prevent overwriting evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "handover": (
        "cube_handover_v1",
        "Left picks red cube, hands it mid-air to right, right places it in the basket, both return home.",
        "4-rigid-task flagship benchmark; supports clean and optional scripted corrective categories.",
    ),
    "stack": (
        "cooperative_stack_bimanual_v1",
        "Two arms concurrently stage and stack three cubes (Blue, Red, Green), then retreat.",
        "Multi-seed randomized planning, Stage 1/2 certification, LeRobot v3 export, and training.",
    ),
    "sorting": (
        "multicolor_cube_sort_v1",
        "Both arms match Red/Blue directly and relay Green via table support to its matching platform.",
        "Multi-seed randomized R-to-L supported relay planning, Stage 1/2, LeRobot v3 export, and training.",
    ),
    "box": (
        "handled_loaded_box_source_v1",
        "Both arms lift a handled box containing 20 loose hex nuts, carry it to the shelf, release, and retreat.",
        "Multi-seed bounded randomization, guarded N1 capture, LeRobot v3 cohort export, and fresh training.",
    ),
}
CATEGORIES = {
    "normal": "cat1_normal",
    "pickup": "cat2_pickup_corr",
    "handover": "cat3_handover_corr",
    "dual": "cat4_dual_corr",
}
DEFAULT_SEEDS = {"handover": 985100, "stack": 991050, "sorting": 996800, "box": 0}
METRICS = {
    "rw_basket": "Primary (SIM): Task Completion — full pickup, mid-air handover, and settled cube inside the basket (≥0.5 s) within 82.5 s; in-jaw slip logged rather than auto-failed; all hard safety guards active.",
    "relaxed_rw_retreat": "Bonus (SIM): same basket completion plus 3 s simultaneous rest + both arms home (within 3°).",
    "strict1050": "Strict (SIM): full task + 3 s rest + both arms home within 52.5 s; in-jaw slip >5 mm or >10 deg fails strict.",
    "strict900": "Crosscheck (SIM): same strict criteria within 45 s.",
    "domain": "simulation only; identical native task/metric for reference policy comparisons",
}


class Held(ValueError):
    pass


def need(ok: bool, message: str) -> None:
    if not ok:
        raise Held(message)


def sha(p: str | Path) -> str:
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def path(v: str | Path) -> str:
    return str(Path(v).expanduser().resolve())


def interpreter(v: str | Path) -> str:
    # Preserve virtualenv symlink path so adjacent pyvenv.cfg resolves correctly.
    raw = str(v)
    if os.sep not in raw and (os.altsep is None or os.altsep not in raw):
        found = shutil.which(raw)
        if found:
            return found
    return os.path.abspath(os.path.expanduser(raw))


def digest(v: str) -> str:
    need(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v), "Expected lowercase SHA-256 hex")
    return v


def require(a: argparse.Namespace, *names: str) -> None:
    for n in names:
        need(getattr(a, n, None) is not None, f"--{n.replace('_', '-')} is required for this route")


def opt(args: list[str], key: str, value: object) -> None:
    if value is not None:
        args.extend([key, str(value)])


def opts(args: list[str], key: str, values: list[str] | None) -> None:
    for v in values or []:
        args.extend([key, str(v)])


def resolve_seed(raw: str | int | None, task: str) -> int:
    if raw is None:
        return DEFAULT_SEEDS[task]
    if isinstance(raw, str) and raw.strip().lower() == "random":
        # Fresh non-reserved pool seed
        return random.SystemRandom().randint(980000, 999000) if task != "box" else random.SystemRandom().randint(1, 50000)
    try:
        val = int(raw)
    except ValueError as exc:
        raise Held(f"Invalid --seed {raw!r}; expected nonnegative integer or 'random'") from exc
    need(val >= 0, "--seed must be >= 0")
    return val


def resolve_asset_root(a: argparse.Namespace) -> Path | None:
    explicit = getattr(a, "asset_root", None) or getattr(a, "robot_asset_root", None)
    if explicit is not None:
        return Path(path(explicit))
    env = os.environ.get("SO101_ASSET_ROOT")
    if env:
        return Path(path(env))
    return None


def resolve_manifest_sha(a: argparse.Namespace, root: Path | None) -> str | None:
    if getattr(a, "manifest_sha", None):
        return digest(a.manifest_sha)
    if root is not None:
        mf = root / "camera_equipped/portable_manifest.json"
        if mf.is_file():
            return sha(mf)
    return None


def resolve_box_source(a: argparse.Namespace, robot_root: Path | None) -> Path | None:
    if getattr(a, "box_source", None):
        return Path(path(a.box_source))
    candidates = [os.environ.get("SO101_BOX_SOURCE")]
    if robot_root is not None:
        candidates.append(str(robot_root / "handled_box_source"))
    candidates.append(str(ROOT / "assets/handled_box_source"))
    for c in candidates:
        if c and (Path(c).expanduser() / "manifest.json").is_file():
            return Path(path(c))
    return None


def asset_args(a: argparse.Namespace, required: bool = True) -> list[str]:
    root = resolve_asset_root(a)
    if root is None:
        need(not required, "Supply --asset-root (or set SO101_ASSET_ROOT) with local licensed dual robot assets.")
        return []
    msha = resolve_manifest_sha(a, root)
    if msha is None:
        need(not required, "Supply --manifest-sha or place camera_equipped/portable_manifest.json under --asset-root.")
        return []
    return [
        "--robot-usd-path",
        str(root / "source_physx_native_hulls_GEOMETRY_ONLY.usd"),
        "--analytical-usd-path",
        str(root / "camera_equipped/robotstudio_camera.usda"),
        "--analytical-manifest-path",
        str(root / "camera_equipped/portable_manifest.json"),
        "--analytical-manifest-sha256",
        msha,
    ]


def guard_args(a: argparse.Namespace, train: bool = False) -> list[str]:
    del train
    need(4096 < a.vram_cap <= 28672 and a.vram_cap > a.idle_cap, "Set a measured VRAM cap <=28672 MiB above idle cap")
    need(4 <= a.hard_min_ram_gib <= a.min_admission_ram_gib <= 256, "Set host RAM bounds with 4 <= hard-min <= min-admission <= 256 GiB")
    need(60 <= a.wall <= 28800, "Bound wall clock to 60–28800 s")
    return [
        "--max-total-vram-mib",
        str(a.vram_cap),
        "--max-idle-vram-mib",
        str(a.idle_cap),
        "--min-admission-ram-gib",
        str(a.min_admission_ram_gib),
        "--hard-min-ram-gib",
        str(a.hard_min_ram_gib),
        "--wall-s",
        str(a.wall),
        "--lock-timeout-s",
        "0",
    ]


def canonical_settings(a: argparse.Namespace) -> None:
    need(a.physics == "ov_physx" and a.motor == "ov_physx_fallback", "Other solver/motor profiles are unqualified")
    need(1 <= a.cert_envs <= 16 and 1 <= a.render_envs <= 16 and 1 <= a.workers <= 12, "Bounded wrapper supports 1–16 worlds and 1–12 workers")
    if a.execute:
        need(
            a.resolution == "480x480" and not a.camera_pose and a.overview_preset is None,
            "Noncanonical camera/resolution is CPU-preview only; separately qualify first",
        )


def common_factory(a: argparse.Namespace) -> list[str]:
    canonical_settings(a)
    v = [
        "--task",
        TASKS[a.task][0],
        "--environment-profile",
        "m16_hybrid_legacy_overhead_v1",
        "--arm-layout",
        "tabletop_parallel_v1",
        "--home-pose",
        "folded_home_v1",
        "--renderer-variant",
        "ovrtx_pathtraced",
        "--resolution",
        a.resolution,
        "--num-cert-envs",
        str(a.cert_envs),
        "--num-render-envs",
        str(a.render_envs),
        "--cpu-workers",
        str(a.workers),
        "--out-dir",
        path(a.out),
        *guard_args(a),
    ]
    opt(v, "--overview-camera-preset", a.overview_preset)
    opts(v, "--custom-camera-pose", a.camera_pose)
    v += asset_args(a, a.execute)
    return v


def command(a: argparse.Namespace, script: str, args: list[str]) -> list[str]:
    return [interpreter(a.python), "-B", str(ROOT / "scripts" / script), *map(str, args)]


def plan(
    a: argparse.Namespace,
    scope: str,
    check: tuple[str, list[str]] | None,
    live: tuple[str, list[str]] | None = None,
    gpu: bool = True,
    outputs: tuple[str, ...] = (),
    blocker: str | None = None,
) -> dict:
    note = TASKS.get(getattr(a, "task", None))
    if (
        blocker is None
        and live
        and gpu
        and a.op in ("expert", "generate", "export", "evaluate")
        and not (a.op == "expert" and (a.gui or a.mode == "gui"))
    ):
        aroot = resolve_asset_root(a)
        if aroot is None:
            live = None
            blocker = "Supply --asset-root (or set SO101_ASSET_ROOT) to enable native GPU execution."
        elif not aroot.is_dir():
            live = None
            blocker = f"--asset-root / SO101_ASSET_ROOT directory does not exist: {aroot}"
        elif (
            getattr(a, "task", None) != "box"
            and not (aroot / "camera_equipped/portable_manifest.json").is_file()
            and not getattr(a, "manifest_sha", None)
        ):
            live = None
            blocker = f"--asset-root is missing camera_equipped/portable_manifest.json (and no --manifest-sha given): {aroot}"
    return {
        "scope": scope,
        "execute_blocker": blocker,
        "task": note[0] if note else None,
        "task_description": note[1] if note else None,
        "qualification": note[2] if note else None,
        "check": command(a, *check) if check else None,
        "execute": command(a, *live) if live else None,
        "execute_gpu": gpu,
        "outputs": list(outputs),
        "metrics": METRICS if a.op == "evaluate" else None,
    }


def _box_code_sha(a: argparse.Namespace) -> str:
    if a.code_sha:
        return digest(a.code_sha)
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from run_handled_box_source import code_sha as compute_box_sha

        return compute_box_sha()
    finally:
        if str(ROOT / "scripts") in sys.path:
            sys.path.remove(str(ROOT / "scripts"))


def make_box_view(a: argparse.Namespace) -> dict:
    need(not a.show_controls and not a.show_storage, "Box native inspector does not show controls or inactive storage")
    need(5 <= a.display_seconds <= 120 and a.display_seconds + 30 <= a.wall <= 300, "Bound native box preview")
    need("--vram-cap" not in getattr(a, "_provided_options", set()) or a.vram_cap == 24576, "Box inspector uses fixed 24576 MiB VRAM cap")
    require(a, "out")
    seed = resolve_seed(a.seed, "box")
    robot_root = resolve_asset_root(a)
    src = resolve_box_source(a, robot_root)
    if a.execute:
        need(robot_root is not None and robot_root.is_dir(), "Supply --asset-root / --robot-asset-root for live box view")
        need(src is not None and (src / "manifest.json").is_file(), "Supply --box-source (or set SO101_BOX_SOURCE) for live box view")
    v = ["--view", a.view, "--seed", str(seed), "--display-seconds", str(a.display_seconds), "--wall-s", str(a.wall), "--max-idle-vram-mib", str(a.idle_cap)]
    if src is not None:
        v += ["--source", str(src)]
    if robot_root is not None:
        v += ["--robot-asset-root", str(robot_root)]
    blocker = None
    live = None
    if robot_root is not None and src is not None:
        csha = _box_code_sha(a)
        live = ("preview_handled_box_source.py", [*v, "--out", path(a.out), "--code-sha", csha, "--execute", "--explicit-go"])
    else:
        blocker = "Set SO101_ASSET_ROOT / SO101_BOX_SOURCE (or pass --asset-root and --box-source) when default box bundle is not present."
    return plan(
        a,
        f"Static native handled-box inspector (view={a.view}, seed={seed}): 20 loose hex nuts + shelf, zero physics steps.",
        ("preview_handled_box_source.py", v),
        live,
        True,
        (path(a.out), path(a.out / "overview.ppm"), path(a.out / "left_wrist.ppm"), path(a.out / "right_wrist.ppm")),
        blocker=blocker,
    )


def make_box_generation(a: argparse.Namespace) -> dict:
    need(a.mode == "headless" and not a.gui, "Box generation runs headless (--gui is handover-only).")
    need(a.category == "normal", "Corrective categories (pickup/handover/dual) are handover-only.")
    need(not (a.render and a.stage1_only), "Choose --render or --stage1-only, not both")
    require(a, "out")
    seed = resolve_seed(a.seed, "box")
    count = 1 if a.op == "expert" else a.count
    need(1 <= count <= 1000, "Use 1–1000 box episodes")
    need(1 <= a.workers <= 12, "Use 1–12 workers")
    export_lerobot = (a.op == "expert" and not a.stage1_only) or (a.op == "generate" and a.render)
    robot_root = resolve_asset_root(a)
    src = resolve_box_source(a, robot_root)
    if a.execute:
        need(robot_root is not None and robot_root.is_dir(), "Supply --asset-root / --robot-asset-root for live box run")
        need(src is not None and (src / "manifest.json").is_file(), "Supply --box-source (or set SO101_BOX_SOURCE) for live box run")
    v = ["--seed", str(seed), "--count", str(count), "--workers", str(a.workers)]
    if src is not None:
        v += ["--source", str(src)]
    if robot_root is not None:
        v += ["--robot-asset-root", str(robot_root)]
    if export_lerobot:
        v.append("--export-lerobot")
    csha = _box_code_sha(a)
    check = ("run_handled_box_source.py", [*v, "--preflight"])
    live = ("run_handled_box_source.py", [*v, "--out", path(a.out), "--code-sha", csha, "--execute", "--explicit-go"])
    outputs = [path(a.out), path(a.out / "owner_receipt.json")]
    if count > 1:
        outputs.append(path(a.out / "box_cohort_receipt.json"))
    if export_lerobot:
        outputs.append(path(a.out / "export/dataset"))
    blocker = None
    if robot_root is None or src is None:
        live = None
        blocker = "Supply --asset-root and --box-source (or set SO101_ASSET_ROOT / SO101_BOX_SOURCE) to execute box capture."
    return plan(
        a,
        f"Guarded N1 handled-box {'expert' if a.op == 'expert' else f'randomized cohort (count={count})'} at seed={seed}, headless.",
        check,
        live,
        True,
        tuple(outputs),
        blocker=blocker,
    )


def make_box_export(a: argparse.Namespace) -> dict:
    require(a, "source_run", "out")
    capture = Path(path(a.source_run))
    cohort = capture / "box_cohort_receipt.json"
    if cohort.is_file():
        v = ["--capture", str(capture)]
        return plan(
            a,
            "CPU-only handled-box cohort LeRobot v3 export (all accepted episodes).",
            ("export_handled_box_source.py", [*v, "--out", path(a.out)]),
            ("export_handled_box_source.py", [*v, "--out", path(a.out), "--explicit-go"]),
            False,
            (path(a.out / "dataset"), path(a.out / "source_export_receipt.json")),
        )
    owner = capture.with_suffix(".owner.json")
    need(capture.is_dir() and owner.is_file(), "Expected handled-box capture directory and adjacent .owner.json (or box_cohort_receipt.json)")
    owner_sha = digest(a.owner_sha) if a.owner_sha else sha(owner)
    need(sha(owner) == owner_sha, "Actual capture owner digest mismatch")
    o = json.loads(owner.read_text())
    need(o.get("status") == "pass" and o.get("code_sha256") and o.get("capture_path") == str(capture), "Capture lacks valid owner proof")
    v = ["--capture", str(capture), "--owner", str(owner), "--owner-sha", owner_sha]
    return plan(
        a,
        "CPU-only handled-box capture admission and standard LeRobot v3 conversion.",
        ("check_handled_box_capture.py", v),
        ("export_handled_box_source.py", [*v, "--out", path(a.out), "--explicit-go"]),
        False,
        (path(a.out / "dataset"), path(a.out / "source_export_receipt.json")),
    )


def make_view(a: argparse.Namespace) -> dict:
    if a.mode == "recorded":
        need(bool(a.dataset) != bool(a.video_dir), "Choose exactly one --dataset or --video-dir")
        v = ["--dataset-dir", path(a.dataset)] if a.dataset else ["--video-dir", path(a.video_dir)]
        v += ["--clip", str(a.clip)]
        require(a, "out")
        return plan(a, "Read-only recorded three-camera HTML playback", ("preview_demo.py", v + ["--check"]), ("preview_demo.py", v + ["--out", path(a.out)]), False, (path(a.out),))
    if a.mode == "info":
        return plan(a, "CPU task/scene/camera contract inspection", ("so101_factory.py", ["inspect", "--task", TASKS[a.task][0], "--profile", "canonical_n1", "--allow-unqualified", "--json"]), None, False)
    if a.task == "box":
        return make_box_view(a)
    need(60 <= a.wall <= 300 and 5 <= a.display_seconds <= 120 and a.wall >= a.display_seconds + 30 and a.idle_cap < a.vram_cap <= 28672, "Bound native viewer display and memory")
    need(4 <= a.hard_min_ram_gib <= a.min_admission_ram_gib <= 256, "Set host RAM bounds with 4 <= hard-min <= min-admission <= 256 GiB")
    require(a, "out")
    seed = resolve_seed(a.seed, a.task)
    asset_root = resolve_asset_root(a)
    blocker = None
    if asset_root is not None and (a.check or a.execute):
        expected_files = (
            "source_physx_native_hulls_GEOMETRY_ONLY.usd",
            "camera_equipped/robotstudio_camera.usda",
            "camera_equipped/portable_manifest.json",
        )
        missing = [rel for rel in expected_files if not (asset_root / rel).is_file()]
        need(
            not missing,
            f"Local dual asset root {asset_root} is missing required file(s): {', '.join(missing)}. "
            "See docs/ASSETS_AND_LICENSES.md for asset preparation.",
        )
    elif asset_root is None:
        blocker = (
            "Supply --asset-root (or set SO101_ASSET_ROOT) pointing to your local licensed dual SO-101 assets "
            "(see docs/ASSETS_AND_LICENSES.md)."
        )
    source_args: list[str] = []
    if a.plan_bundle is not None:
        source_args += ["--plan-bundle-dir", path(a.plan_bundle)]
        if a.bundle_sha is not None:
            source_args += ["--expected-bundle-manifest-sha256", digest(a.bundle_sha)]
    v = [
        "--task",
        TASKS[a.task][0],
        *asset_args(a, required=a.check or a.execute),
        *source_args,
        "--seed",
        str(seed),
        "--out",
        path(a.out),
        "--wall-s",
        str(a.wall),
        "--display-seconds",
        str(a.display_seconds),
        "--max-total-vram-mib",
        str(a.vram_cap),
        "--max-idle-vram-mib",
        str(a.idle_cap),
        "--min-admission-ram-gib",
        str(a.min_admission_ram_gib),
        "--hard-min-ram-gib",
        str(a.hard_min_ram_gib),
    ]
    if a.show_controls:
        v.append("--show-controls")
    if a.show_storage and a.task == "handover":
        v.append("--show-storage")
    v += ["--view", a.view]
    if a.capture_sensors or a.view != "perspective":
        v.append("--capture-sensors")
    live = ("preview_native_scene.py", [*v, "--execute", "--explicit-go"]) if asset_root is not None else None
    return plan(
        a,
        f"Static native scene inspector for {a.task} (view={a.view}, seed={seed}); no physics stepping.",
        ("preview_native_scene.py", v),
        live,
        True,
        (path(a.out),),
        blocker=blocker,
    )


def source_receipt(a: argparse.Namespace) -> tuple[Path, Path, str, str]:
    require(a, "source_run")
    base = Path(path(a.source_run))
    r = base / "stage1_cert/stage1_cert_receipt.json"
    prov_owner = base / "stage1_owner_provenance.json"
    o = prov_owner if prov_owner.is_file() else (base / "owner_receipt.json")
    need(r.is_file() and o.is_file(), "Expected source-run/stage1_cert/stage1_cert_receipt.json and stage1_owner_provenance.json (or owner_receipt.json)")
    d = json.loads(r.read_text())
    owner = json.loads(o.read_text())
    rh = sha(r)
    prov = d["provenance"]
    st = owner["stages"]["stage1"]
    need(prov["task_id"] == TASKS[a.task][0] and prov["run_request_digest"] == owner["run_request_digest"] and owner["artifacts"]["stage1_receipt_sha256"] == rh, "Task/source/owner lineage mismatch")
    need(owner["status"] == "pass" and st.get("status", "pass") == "pass" and st["exit_code"] == 0 and st["cleanup_completed"] and st["pgid_reaped"] and st["post_idle_verified"] and d["accepted_count"] > 0, "Stage1 source not accepted/released")
    return r, o, rh, prov["run_request_digest"]


def make_stage2_render_plan(a: argparse.Namespace) -> dict:
    """Build a Stage-2-only render & LeRobot v3 export plan reusing a preserved Stage-1 receipt."""
    require(a, "out")
    r, o, rh, run = source_receipt(a)
    src = json.loads(r.read_text())
    job = src["provenance"].get("job_spec") or {}
    if getattr(a, "cert_envs", None) is None:
        a.cert_envs = int(job.get("num_cert_envs", src["num_envs"]))
    if getattr(a, "render_envs", None) is None:
        a.render_envs = int(job.get("num_render_envs", a.cert_envs))
    if getattr(a, "workers", None) is None:
        a.workers = int(job.get("cpu_workers", 1))
    v = common_factory(a) + [
        "--stage1-receipt",
        str(r),
        "--stage1-owner-receipt",
        str(o),
        "--expected-stage1-receipt-sha256",
        rh,
        "--expected-stage1-run-request-digest",
        run,
    ]
    if a.task == "sorting" and getattr(a, "proof", None) and getattr(a, "proof_sha", None):
        v += ["--supported-source-proof", path(a.proof), "--expected-supported-source-proof-sha256", digest(a.proof_sha)]
    live = v + (["--allow-unqualified-task"] if a.task != "handover" else [])
    return plan(
        a,
        f"Stage 2 synchronized RGB render and LeRobot v3 export for {a.task} (reusing preserved Stage 1 receipt).",
        ("run_two_stage_factory.py", ["--mode", "stage2_only", *v]),
        ("run_two_stage_factory.py", ["--mode", "stage2_only", *live, "--execute", "--explicit-go"]),
        True,
        (path(a.out / "dataset/lerobot_v3_dataset"), path(a.out / "dataset/sha256_manifest.json"), path(a.out / "owner_receipt.json")),
    )


def make_generation(a: argparse.Namespace) -> dict:
    if getattr(a, "resume_stage2", None) is not None:
        need(a.task != "box", "For box Stage-2 export retry, use: factory.py export --task box --format lerobot --source-run <dir>")
        need(not a.stage1_only and not (a.gui or a.mode == "gui"), "Cannot combine --resume-stage2 with --stage1-only or --gui")
        a.source_run = a.resume_stage2
        return make_stage2_render_plan(a)
    if a.task == "box":
        return make_box_generation(a)
    need(not (a.render and a.stage1_only), "Choose --render or --stage1-only, not both")
    need(a.op == "expert" or not (a.gui or a.mode == "gui"), "Bulk generation runs headless; --gui is only for single-demo handover expert")
    if a.task != "handover":
        need(a.category == "normal", "Corrective categories (pickup/handover/dual) are handover-only.")
    if a.op == "expert" and (a.gui or a.mode == "gui"):
        need(a.task == "handover", "Moving GUI viewer is supported for accepted handover expert episodes only")
        require(a, "out")
        if a.source_run:
            r, o, _, _ = source_receipt(a)
            d = json.loads(r.read_text())
            need(d["attempted_count"] == d["accepted_count"] == 1 and d["num_envs"] == 1, "GUI expects one accepted N1 episode")
            a.stage1_owner = o
            a.stage1_owner_sha = sha(o)
        require(a, "stage1_owner", "stage1_owner_sha")
        v = ["--stage1-owner", path(a.stage1_owner), "--stage1-owner-sha", digest(a.stage1_owner_sha), "--out", path(a.out), "--idle-mib", str(a.idle_cap)]
        live = None
        if a.approval or a.approval_sha:
            require(a, "approval", "approval_sha")
            live = ("preview_live_handover.py", [*v, "--approval", path(a.approval), "--approval-sha", digest(a.approval_sha), "--execute", "--explicit-go"])
        return plan(a, "Moving GUI replay of one accepted native handover episode", ("preview_live_handover.py", v), live, True, (path(a.out),))

    require(a, "out")
    if a.op == "generate" and a.task == "sorting" and a.count >= 5 and "--wall" not in getattr(a, "_provided_options", set()):
        a.wall = max(int(a.wall), 1800)
    v = common_factory(a)
    seed = resolve_seed(a.seed, a.task)
    count = 1 if a.op == "expert" else a.count
    need(1 <= count <= 1000, "Use 1–1000 candidate attempts")
    if a.plan_bundle is not None:
        v += ["--plan-bundle-dir", path(a.plan_bundle)]
        if a.bundle_sha is not None:
            v += ["--expected-bundle-manifest-sha256", digest(a.bundle_sha)]
    if a.task == "sorting" and a.relay_reference is not None:
        v += ["--supported-sort-relay-reference-cert", path(a.relay_reference)]
    if a.task == "stack":
        if a.capture_correction_source:
            v.append("--capture-simscale-source-boundary")
        if a.correction_source or a.correction_sha:
            require(a, "correction_source", "correction_sha")
            v += ["--enable-simscale-grasp-correction", "--simscale-source-cert-npz", path(a.correction_source), "--simscale-source-cert-sha256", digest(a.correction_sha)]
    v += ["--categories", CATEGORIES[a.category], "--count-per-category", str(count), "--seed-base", str(seed), "--workspace-mode", a.workspace]
    if a.source_parquet and a.task == "handover":
        v += ["--source-parquet", path(a.source_parquet)]
    mode = "full" if ((a.op == "expert" and not a.stage1_only) or (a.op == "generate" and a.render)) else "stage1_only"
    outputs = [path(a.out / "stage1_cert"), path(a.out / "owner_receipt.json")]
    if mode == "full":
        outputs += [path(a.out / "dataset/lerobot_v3_dataset"), path(a.out / "dataset/sha256_manifest.json")]
    extra_live = ["--allow-unqualified-task"] if a.task != "handover" else []
    return plan(
        a,
        f"{'Expert single demo' if a.op == 'expert' else f'Bulk generation (count={count}, workers={a.workers})'} for {a.task} (seed={seed}, category={a.category}, mode={mode}).",
        ("run_two_stage_factory.py", ["--mode", "plan_only", *v]),
        ("run_two_stage_factory.py", ["--mode", mode, *v, *extra_live, "--execute", "--explicit-go"]),
        True,
        tuple(outputs),
    )


def existing_dataset(a: argparse.Namespace) -> Path:
    need(bool(a.dataset) != bool(a.source_run), "Choose --dataset or --source-run")
    if a.dataset:
        return Path(path(a.dataset))
    root = Path(path(a.source_run))
    ds = root / "dataset/lerobot_v3_dataset"
    if not ds.is_dir() and (root / "export/dataset").is_dir():
        return root / "export/dataset"
    meta = root / "dataset"
    ownerp = root / "owner_receipt.json"
    need(ownerp.is_file() and (meta / "dataset_manifest.json").is_file(), "Expect completed native Stage2 owner and dataset manifest")
    o = json.loads(ownerp.read_text())
    m = json.loads((meta / "dataset_manifest.json").read_text())
    st = o["stages"]["stage2"]
    need(o["status"] == "pass" and st["exit_code"] == 0 and st["cleanup_completed"] and st["pgid_reaped"] and st["post_idle_verified"], "Stage2 owner not released/pass")
    need(m.get("task_id") == TASKS[a.task][0] or (m.get("task_id") is None and a.task == "handover" and "job_spec" not in m), "Existing dataset task mismatch")
    need(m["total_episodes"] > 0 and m["total_frames"] > 0, "Dataset empty")
    return ds


def make_export(a: argparse.Namespace) -> dict:
    if a.task == "box" and a.format == "lerobot":
        return make_box_export(a)
    if a.format == "cosmos":
        require(a, "out", "dataset")
        v = ["--dataset", path(a.dataset), "--out", path(a.out), "--data-profile", a.data_profile]
        return plan(a, "CPU Cosmos training contract export", None, ("export_cosmos_training_contract.py", v), False, (path(a.out),))
    if a.format == "verify":
        ds = existing_dataset(a)
        v = ["--dataset-dir", str(ds), "--require-causal12-only" if a.causal12 else "--require-causal-36d"]
        if a.manifest or a.manifest_sha:
            require(a, "manifest", "manifest_sha")
            v += ["--sha256-manifest" if a.causal12 else "--factory-manifest", path(a.manifest), "--expected-manifest-sha256", digest(a.manifest_sha)]
        elif a.source_run and not a.causal12:
            mf = Path(path(a.source_run)) / "dataset/sha256_manifest.json"
            if mf.is_file():
                v += ["--factory-manifest", str(mf), "--expected-manifest-sha256", sha(mf)]
        return plan(a, "CPU LeRobot v3 causal schema verification", ("verify_dataset.py", v), None, False, (str(ds),))
    return make_stage2_render_plan(a)


def verified_manifest(a: argparse.Namespace) -> tuple[str, str]:
    from bimanual_so101.core.paths import resolve_safe_manifest_path, validate_portable_manifest_keys

    require(a, "dataset", "manifest", "manifest_sha")
    root = Path(path(a.dataset))
    m = Path(path(a.manifest))
    expected = digest(a.manifest_sha)
    need(m.is_file() and sha(m) == expected, "Manifest file does not match SHA-256")
    d = json.loads(m.read_text())
    need(isinstance(d, dict) and d, "Nonempty relative payload manifest required")
    try:
        validate_portable_manifest_keys(d.keys())
    except ValueError as exc:
        raise Held(f"Invalid dataset manifest keys: {exc}") from exc
    for k, v in d.items():
        need(isinstance(k, str) and isinstance(v, str), "Only safe relative payload entries are supported")
        try:
            q = resolve_safe_manifest_path(root, k, require_file=True)
        except ValueError as exc:
            raise Held(f"Unsafe or missing dataset payload {k!r}: {exc}") from exc
        digest(v)
        if a.check or a.execute:
            need(sha(q) == v, "Dataset payload SHA mismatch: " + k)
    needed = {"meta/info.json", "meta/stats.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet"}
    need(needed <= set(d), "Manifest does not cover all required metadata/data files")
    actual = {p.relative_to(root).as_posix() for top in ("videos", "data", "meta") for p in (root / top).rglob("*") if p.is_file()}
    need(actual <= set(d), "Manifest omits dataset payload files")
    return str(root), str(m)


def make_custom_cosmos(a: argparse.Namespace) -> dict:
    require(a, "dataset", "manifest", "manifest_sha", "hub_cache", "out", "updates", "save_every_applied")
    need(not a.resume and not a.resume_config and not a.start_draws and a.start_step is None, "Fresh custom Cosmos does not offer resume")
    need(500 < a.updates <= 32000 and 1 <= a.save_every_applied <= a.updates and a.updates % a.save_every_applied == 0, "Applied updates must be in (500, 32000] and divisible by --save-every-applied")
    need(60 <= a.wall <= 43200, "Bound custom Cosmos wall time")
    need(
        not ({"--vram-cap", "--idle-cap", "--seed", "--workers", "--phys-batch", "--eff-batch", "--batch-size", "--target-draws", "--stage", "--gate-stop", "--milestone-draws", "--backbone"} & getattr(a, "_provided_options", set())),
        "Custom Cosmos uses fixed native recipe settings; configure --updates, --save-every-applied, and --wall only.",
    )
    ds = Path(path(a.dataset))
    mf = Path(path(a.manifest))
    need(mf.is_file() and sha(mf) == digest(a.manifest_sha), "Dataset payload manifest digest mismatch")
    side = mf.parent / "dataset_manifest.json"
    causal = mf.parent / "stage2_causal_36d_receipt.json"
    box_rec = mf.parent / "source_export_receipt.json"
    if side.is_file() and causal.is_file():
        table = json.loads(side.read_text())
        task_id = table.get("task_id")
        need(task_id == TASKS[a.task][0] or (task_id is None and a.task == "handover" and "job_spec" not in table), "Dataset manifest task_id mismatch")
    elif a.task == "box" and box_rec.is_file():
        table = json.loads(box_rec.read_text())
        need(table.get("task_id") in (None, TASKS["box"][0]), "Box export receipt task_id mismatch")
    else:
        raise Held("Fresh Cosmos requires dataset_manifest.json + stage2_causal_36d_receipt.json (or source_export_receipt.json for box).")
    v = ["--dataset", str(ds), "--manifest", str(mf), "--manifest-sha", a.manifest_sha, "--hub-cache", path(a.hub_cache), "--out", path(a.out), "--updates", str(a.updates), "--save-every-applied", str(a.save_every_applied), "--wall-s", str(a.wall)]
    check = v + ["--mode", "plan"]
    if a.cpu_receipt and not a.cpu_receipt_sha:
        check = v + ["--mode", "cpu-preflight", "--cpu-receipt", path(a.cpu_receipt)]
    live = None
    blocker = None
    if a.cpu_receipt_sha:
        require(a, "cpu_receipt")
        need(Path(path(a.cpu_receipt)).is_file() and sha(a.cpu_receipt) == digest(a.cpu_receipt_sha), "CPU proof digest mismatch")
        live = ("train_cosmos_custom.py", [*v, "--mode", "execute", "--cpu-receipt", path(a.cpu_receipt), "--cpu-receipt-sha", a.cpu_receipt_sha, "--explicit-go"])
    else:
        blocker = "Run --check with --cpu-receipt on a fresh receipt path, review proof, then supply --cpu-receipt-sha to execute."
    return plan(a, f"Fresh Cosmos3-Edge rank32 training for {a.task} (native LeRobot v3 dataset).", ("train_cosmos_custom.py", check), live, True, (path(a.out),), blocker=blocker)


def make_train(a: argparse.Namespace) -> dict:
    if a.model == "diffusion" and getattr(a, "profile", None) == "laptop_8gb":
        raise SystemExit(
            "HOLD: Diffusion H32 (293.1M params) is NOT qualified for 8 GB laptops (estimated >8 GB total VRAM with optimizer/EMA/video buffers). "
            "Use --model act or --model smolvla with --profile laptop_8gb, or run Diffusion on >=16–24 GB VRAM."
        )
    if a.model == "smolvla":
        require(a, "dataset", "out")
        v = [
            "--dataset-dir", path(a.dataset),
            "--repo-id", a.repo_id,
            "--output-dir", path(a.out),
            "--video-backend", a.video_backend,
            "--eff-batch", "16",
            "--workers", str(a.workers),
            "--seed", str(a.seed),
            "--max-total-vram-mib", str(a.vram_cap),
            "--max-idle-vram-mib", str(a.idle_cap),
            "--min-admission-ram-gib", str(a.min_admission_ram_gib),
            "--hard-min-ram-gib", str(a.hard_min_ram_gib),
            "--wall-s", str(a.wall),
        ]
        opt(v, "--profile", getattr(a, "profile", None))
        opt(v, "--max-updates", getattr(a, "max_updates", None))
        opt(v, "--pretrained-path", getattr(a, "pretrained_path", None))
        if a.lerobot_python:
            v += ["--lerobot-python", interpreter(a.lerobot_python)]
        if "--phys-batch" in getattr(a, "_provided_options", set()):
            v += ["--phys-batch", str(a.phys_batch)]
        return plan(
            a,
            f"Guarded SmolVLA training for {a.task} (profile={getattr(a, 'profile', None) or 'default'}, video_backend={a.video_backend}).",
            ("train_smolvla.py", v + ["--dry-run"]),
            ("train_smolvla.py", v + ["--execute", "--explicit-go"]),
            True,
            (path(a.out),),
        )
    if a.model == "cosmos" and a.data_profile == "fresh":
        return make_custom_cosmos(a)
    if a.data_profile in ("historical", "causal12"):
        need(a.task == "handover", "Historical/causal12 pinned reference recipes are handover Clean100 only; use --data-profile fresh for other tasks.")
    need(a.updates is None and a.save_every_applied is None, "--updates/--save-every-applied belong to fresh Cosmos only")
    require(a, "dataset", "out")
    if a.model == "cosmos":
        require(a, "hub_cache")
        need(not a.resume and not a.resume_config and not a.start_draws and a.start_step is None, "Portable Cosmos wrapper is fresh-only")
        v = ["--dataset", path(a.dataset), "--hub-cache", path(a.hub_cache), "--out", path(a.out), "--data-profile", a.data_profile, "--wall-s", str(a.wall)]
        check = v + ["--mode", "plan"]
        if a.cpu_receipt:
            check = v + ["--mode", "cpu-preflight", "--cpu-receipt", path(a.cpu_receipt)]
        live = None
        if a.cpu_receipt and a.cpu_receipt_sha:
            live = ("train_cosmos.py", v + ["--mode", "execute", "--cpu-receipt", path(a.cpu_receipt), "--cpu-receipt-sha", digest(a.cpu_receipt_sha), "--explicit-go"])
        return plan(a, "Cosmos3-Edge Clean100 reference training recipe", ("train_cosmos.py", check), live, True, (path(a.out),))
    require(a, "backbone")
    ds, m = verified_manifest(a)
    v = ["--dataset-dir", ds, "--sha256-manifest", m, "--backbone-path", path(a.backbone), "--output-dir", path(a.out), "--seed", str(a.seed), *guard_args(a, train=True)]
    if a.data_profile != "historical":
        v.append("--custom-ablation")
    if a.model == "act":
        need(not a.resume_config and a.start_step is None, "ACT resume uses --resume and --start-draws")
        need((a.start_draws > 0) == bool(a.resume), "ACT --resume requires positive --start-draws")
        v += ["--recipe", "adaptive_1792k", "--phys-batch", str(a.phys_batch), "--eff-batch", str(a.eff_batch), "--start-draws", str(a.start_draws), "--target-draws", str(a.target_draws), "--precision", "bf16_fp32loss", "--kernel-mode", "fast_equiv", "--video-backend", a.video_backend, "--lr-scale-mode", "sqrt", "--workers", str(a.workers), "--prefetch", "2"]
        opt(v, "--profile", getattr(a, "profile", None))
        opt(v, "--max-updates", getattr(a, "max_updates", None))
        opt(v, "--pretrained-path", getattr(a, "pretrained_path", None))
        opt(v, "--resume", path(a.resume) if a.resume else None)
        opt(v, "--milestone-draws", a.milestone_draws)
        script = "train_act.py"
    else:
        need(not a.start_draws, "Diffusion resume uses --start-step, not --start-draws")
        if a.stage == "initial_12p5k":
            need(not a.resume and not a.resume_config and a.start_step is None, "Fresh Diffusion forbids resume parameters")
        else:
            require(a, "resume", "resume_config")
        v += ["--stage", a.stage, "--batch-size", str(a.batch_size), "--num-workers", str(a.workers)]
        opt(v, "--source-checkpoint", path(a.resume) if a.resume else None)
        opt(v, "--resume-config", path(a.resume_config) if a.resume_config else None)
        opt(v, "--start-step", a.start_step)
        opt(v, "--gate-stop", a.gate_stop)
        script = "train_diffusion.py"
    return plan(a, f"Native {a.model} training for {a.task} (data_profile={a.data_profile}).", (script, v + ["--dry-run"]), (script, v + ["--execute", "--explicit-go"]), True, (path(a.out),))


def make_evaluate(a: argparse.Namespace) -> dict:
    need(a.task == "handover", "Built-in closed-loop policy evaluator is currently handover; see docs/EVALUATION_AND_RESULTS.md to wire stack, sorting, box, or custom evaluators.")
    require(a, "checkpoint", "out", "lerobot_python")
    need(1 <= a.num_envs <= 16, "Evaluation --num-envs must be in 1..16")
    need(4 <= a.hard_min_ram_gib <= a.min_admission_ram_gib <= 256, "Set host RAM bounds with 4 <= hard-min <= min-admission <= 256 GiB")
    assets = asset_args(a, a.execute)
    if a.model == "cosmos":
        require(a, "dataset", "hub_cache")
        v = [
            "--bundle", path(a.checkpoint), "--dataset", path(a.dataset), "--hub-cache", path(a.hub_cache),
            "--lerobot-python", interpreter(a.lerobot_python), "--split", a.split, "--record-videos", a.record_videos,
            "--num-envs", str(a.num_envs),
            "--max-total-vram-mib", str(a.vram_cap),
            "--max-idle-vram-mib", str(a.idle_cap),
            "--min-admission-ram-gib", str(a.min_admission_ram_gib),
            "--hard-min-ram-gib", str(a.hard_min_ram_gib),
            "--out", path(a.out), *assets,
        ]
        live = None
        if a.qualification or a.qualification_sha or a.approval or a.approval_sha:
            require(a, "qualification", "qualification_sha")
            v += ["--qualification", path(a.qualification), "--qualification-sha", digest(a.qualification_sha)]
            if a.approval or a.approval_sha:
                require(a, "approval", "approval_sha")
                live = ("eval_cosmos_portable.py", [*v, "--approval", path(a.approval), "--approval-sha", digest(a.approval_sha), "--execute", "--explicit-go"])
        res = plan(a, f"Portable guarded Cosmos evaluation (split={a.split}, num_envs={a.num_envs}: 20 nominal + 20 randomized for locked40).", ("eval_cosmos_portable.py", v), live, True, (path(a.out),))
        res["record_videos"] = a.record_videos
        res["studio_command"] = f"python scripts/factory.py studio --runs-dir {path(a.out)} --videos-dir {path(a.out / 'videos')}"
        return res
    v = [
        "--policy-type", a.model, "--checkpoint-dir", path(a.checkpoint), "--split", a.split,
        "--record-videos", a.record_videos, "--execution-horizon", "8", "--flow-seed", "0",
        "--num-envs", str(a.num_envs), "--render-mode", "factory_exact",
        "--dtype", "float32" if a.model == "act" else "bfloat16",
        "--lerobot-python", interpreter(a.lerobot_python), "--output-dir", path(a.out),
        "--max-total-vram-mib", str(a.vram_cap),
        "--max-idle-vram-mib", str(a.idle_cap),
        "--min-admission-ram-gib", str(a.min_admission_ram_gib),
        "--hard-min-ram-gib", str(a.hard_min_ram_gib),
        "--max-wall-s", str(a.wall), *assets,
    ]
    if a.model == "act" and a.split == "locked40":
        if a.diagnostic:
            v.append("--unselected-diagnostic")
        else:
            require(a, "selection", "evidence_root", "selection_sha")
            v += ["--act-selection", path(a.selection), "--act-evidence-root", path(a.evidence_root), "--act-selection-sha256", digest(a.selection_sha)]
    res = plan(a, f"Native guarded handover evaluation (split={a.split}).", ("eval_closed_loop.py", v + ["--plan-only"]), ("eval_closed_loop.py", v + ["--execute", "--explicit-go"]), True, (path(a.out),))
    res["record_videos"] = a.record_videos
    res["studio_command"] = f"python scripts/factory.py studio --runs-dir {path(a.out)} --videos-dir {path(a.out / 'videos')}"
    return res


def global_opts(p: argparse.ArgumentParser, task: bool = True, resources: bool = False, assets: bool = False) -> None:
    if task:
        p.add_argument("--task", choices=TASKS, default="handover")
    p.add_argument("--python", type=Path, default=Path(sys.executable), help="Python interpreter for delegated command")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="Default: print JSON plan without executing")
    g.add_argument("--check", action="store_true", help="Run CPU preflight check")
    g.add_argument("--execute", action="store_true", help="Execute through the guarded native owner")
    p.add_argument("--explicit-go", action="store_true")
    p.add_argument("--out", type=Path)
    if assets:
        p.add_argument("--asset-root", type=Path)
        p.add_argument("--manifest-sha")
    if p.prog.split()[-1] in ("view", "expert", "generate"):
        p.add_argument("--box-source", type=Path)
        p.add_argument("--robot-asset-root", type=Path)
        p.add_argument("--code-sha")
    if resources:
        p.add_argument("--vram-cap", type=int, default=16384)
        p.add_argument("--idle-cap", type=int, choices=(2048, 4096, 5120), default=4096)
        p.add_argument("--min-admission-ram-gib", type=int, default=24)
        p.add_argument("--hard-min-ram-gib", type=int, default=20)
        p.add_argument("--wall", type=int, default=900)


def scene_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--physics", choices=("ov_physx",), default="ov_physx")
    p.add_argument("--motor", choices=("ov_physx_fallback",), default="ov_physx_fallback")
    p.add_argument("--resolution", default="480x480")
    p.add_argument("--overview-preset")
    p.add_argument("--camera-pose", action="append", default=[])
    p.add_argument("--cert-envs", type=int, default=1)
    p.add_argument("--render-envs", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--profile", choices=("laptop_8gb", "canonical_n1", "canonical_n16_32g"), default=None, help="Optional hardware preset (e.g., laptop_8gb caps VRAM at 7168 MiB with N=1)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="op", required=True)
    s.add_parser("list", help="List all 4 rigid tasks")
    q = s.add_parser("describe", help="Show task description and settings")
    q.add_argument("--task", choices=TASKS, default="handover")

    q = s.add_parser("view", help="Inspect scene (perspective, overview, left_wrist, right_wrist) or playback recorded video")
    global_opts(q, resources=True, assets=True)
    q.add_argument("--source-run", type=Path)
    q.add_argument("--plan-bundle", type=Path)
    q.add_argument("--bundle-sha")
    q.add_argument("--mode", choices=("static", "info", "recorded"), default="static")
    q.add_argument("--seed", default=None, help="Integer seed or 'random'")
    q.add_argument("--display-seconds", type=int, default=15)
    q.add_argument("--show-controls", action="store_true")
    q.add_argument("--show-storage", action="store_true")
    q.add_argument("--capture-sensors", action="store_true")
    q.add_argument("--view", choices=("perspective", "overview", "left_wrist", "right_wrist"), default="perspective")
    q.add_argument("--dataset", type=Path)
    q.add_argument("--video-dir", type=Path)
    q.add_argument("--clip", type=int, default=0)
    q.add_argument("--profile", choices=("laptop_8gb", "canonical_n1", "canonical_n16_32g"), default=None, help="Optional hardware preset (e.g., laptop_8gb caps VRAM at 7168 MiB and RAM at 12/6 GiB)")
    q.set_defaults(wall=120)

    for op in ("expert", "generate"):
        q = s.add_parser(op, help="Run 1 expert demo" if op == "expert" else "Generate randomized clean demos (or handover corrective)")
        global_opts(q, resources=True, assets=True)
        scene_opts(q)
        q.add_argument("--seed", default=None, help="Integer seed base or 'random'")
        q.add_argument("--count", type=int, default=10)
        q.add_argument("--category", choices=CATEGORIES, default="normal")
        q.add_argument("--workspace", choices=("parity_15mm_10deg", "coverage_20mm_15deg"), default="coverage_20mm_15deg")
        q.add_argument("--source-parquet", type=Path)
        q.add_argument("--render", action="store_true")
        q.add_argument("--stage1-only", action="store_true")
        q.add_argument("--plan-bundle", type=Path)
        q.add_argument("--bundle-sha")
        q.add_argument("--relay-reference", type=Path)
        q.add_argument("--correction-source", type=Path)
        q.add_argument("--correction-sha")
        q.add_argument("--capture-correction-source", action="store_true")
        q.add_argument("--mode", choices=("headless", "gui"), default="headless")
        q.add_argument("--gui", action="store_true", help="Alias for --mode gui (handover expert only)")
        q.add_argument("--source-run", type=Path)
        q.add_argument("--resume-stage2", type=Path, help="Retry Stage 2 rendering alone from a run dir with preserved stage1_cert/ and stage1_owner_provenance.json")
        q.add_argument("--stage1-owner", type=Path)
        q.add_argument("--stage1-owner-sha")
        q.add_argument("--approval", type=Path)
        q.add_argument("--approval-sha")

    q = s.add_parser("export", help="Export accepted episodes to LeRobot v3, verify schema, or export Cosmos contract")
    global_opts(q, resources=True, assets=True)
    scene_opts(q)
    q.set_defaults(cert_envs=None, render_envs=None, workers=None)
    q.add_argument("--owner-sha")
    q.add_argument("--manifest", type=Path)
    q.add_argument("--format", choices=("lerobot", "verify", "cosmos"), default="lerobot")
    q.add_argument("--source-run", type=Path)
    q.add_argument("--proof", type=Path)
    q.add_argument("--proof-sha")
    q.add_argument("--dataset", type=Path)
    q.add_argument("--causal12", action="store_true")
    q.add_argument("--data-profile", choices=("historical", "causal12"), default="causal12")

    q = s.add_parser("train", help="Train ACT, Diffusion, or Cosmos3-Edge on LeRobot v3 data")
    global_opts(q, resources=True)
    q.add_argument("--updates", type=int)
    q.add_argument("--save-every-applied", type=int)
    q.add_argument("--model", choices=("act", "diffusion", "cosmos", "smolvla"), required=True)
    q.add_argument("--profile", choices=("laptop_8gb", "canonical_n1", "canonical_n16_32g"), default=None, help="Optional hardware preset (e.g., laptop_8gb caps VRAM at 7168 MiB, RAM at 12/6 GiB)")
    q.add_argument("--max-updates", type=int, default=None, help="Optional bounded optimizer-update cap for short qualification probes (ACT/SmolVLA)")
    q.add_argument("--repo-id", default="local/so101-custom", help="LeRobot --dataset.repo_id identifier (SmolVLA)")
    q.add_argument("--pretrained-path", default=None, help="Base model ID or local snapshot directory (SmolVLA, e.g. local lerobot/smolvla_base snapshot)")
    q.add_argument("--lerobot-python", type=Path, default=None, help="Python executable inside .venv-train (SmolVLA)")
    q.add_argument("--dataset", type=Path)
    q.add_argument("--manifest", type=Path)
    q.add_argument("--manifest-sha")
    q.add_argument("--backbone", type=Path)
    q.add_argument("--data-profile", choices=("historical", "causal12", "fresh"), default="fresh")
    q.add_argument("--seed", type=int, default=1000)
    q.add_argument("--workers", type=int, default=8)
    q.add_argument("--video-backend", choices=("torchcodec", "pyav"), default="torchcodec", help="Video decoder backend for ACT training (default torchcodec; use pyav if FFmpeg Full Shared DLLs are unavailable)")
    q.add_argument("--phys-batch", type=int, default=24)
    q.add_argument("--eff-batch", type=int, default=96)
    q.add_argument("--start-draws", type=int, default=0)
    q.add_argument("--target-draws", type=int, default=1792000)
    q.add_argument("--milestone-draws")
    q.add_argument("--resume", type=Path)
    q.add_argument("--resume-config", type=Path)
    q.add_argument("--start-step", type=int)
    q.add_argument("--gate-stop", type=int)
    q.add_argument("--stage", choices=("initial_12p5k", "cont_16k", "tail_32k"), default="initial_12p5k")
    q.add_argument("--batch-size", type=int, default=64)
    q.add_argument("--hub-cache", type=Path)
    q.add_argument("--cpu-receipt", type=Path)
    q.add_argument("--cpu-receipt-sha")
    q.set_defaults(vram_cap=28672, wall=3600)

    q = s.add_parser("evaluate", help="Evaluate checkpoint on dev4, dev8, or locked40 (handover benchmark)")
    global_opts(q, resources=True, assets=True)
    q.add_argument("--model", choices=("act", "diffusion", "cosmos"), required=True)
    q.add_argument("--checkpoint", type=Path)
    q.add_argument("--lerobot-python", type=Path)
    q.add_argument("--split", choices=("dev4", "dev8", "locked40"), default="dev4")
    q.add_argument("--record-videos", choices=("none", "failed", "passed", "all"), default="none", help="Save per-seed rollout MP4s into <out>/videos/seed_<id>.mp4")
    q.add_argument("--open-studio", action="store_true", help="Print Eval Studio v3.1 launch hint for inspecting results and videos")
    q.add_argument("--selection", type=Path)
    q.add_argument("--selection-sha")
    q.add_argument("--evidence-root", type=Path)
    q.add_argument("--diagnostic", action="store_true")
    q.add_argument("--dataset", type=Path)
    q.add_argument("--hub-cache", type=Path)
    q.add_argument("--qualification", type=Path)
    q.add_argument("--qualification-sha")
    q.add_argument("--approval", type=Path)
    q.add_argument("--approval-sha")
    q.add_argument("--num-envs", type=int, default=16, help="Number of parallel eval environments (1..16; laptop_8gb sets 1)")
    q.add_argument("--profile", choices=("laptop_8gb", "canonical_n1", "canonical_n16_32g"), default=None, help="Optional hardware preset (e.g., laptop_8gb runs N=1 sequential eval with 7168 MiB VRAM cap)")
    q.set_defaults(vram_cap=28672, wall=3600)

    q = s.add_parser("studio", help="Launch read-only Eval Studio v3 (leaderboard, video inspector & HTML export)")
    q.add_argument("--runs-dir", type=Path, action="append", default=None, help="Directory to scan for eval receipts (repeatable; defaults to results/)")
    q.add_argument("--videos-dir", type=Path, action="append", default=None, help="Directory to serve rollout videos/GIFs (repeatable; defaults to assets/media/eval/)")
    q.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN sharing)")
    q.add_argument("--port", type=int, default=8420, help="Bind port (default 8420)")
    q.add_argument("--export-html", type=Path, default=None, help="Write standalone HTML snapshot and exit")
    q.add_argument("--dry-run", action="store_true", help="Print JSON server configuration without binding a port")
    return p


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    a = build_parser().parse_args(raw)
    a._provided_options = {x.split("=", 1)[0] for x in raw if x.startswith("--")}
    if a.op == "describe":
        tid, desc, scope = TASKS[a.task]
        print(
            json.dumps(
                {
                    "task": a.task,
                    "native_id": tid,
                    "description": desc,
                    "readiness": scope,
                    "physics": "OVPhysX, 60 Hz substeps / 20 Hz control",
                    "motor": "ov_physx_fallback kp=17.8 kd=0.60 limit=3.35 Nm",
                    "cameras": ["overview", "left_wrist", "right_wrist"],
                    "resolution_hw": [480, 480],
                    "actions": "12 absolute joint targets (rad)",
                    "guide": "docs/FACTORY_CLI.md",
                    "task_guide": "docs/TASKS_AND_DEMO_WORKFLOW.md",
                },
                indent=2,
            )
        )
        return 0
    if a.op in ("view", "expert", "generate", "export", "train", "evaluate") and getattr(a, "profile", None):
        prof_path = ROOT / "configs/data_factory_profiles" / f"{a.profile}.json"
        if prof_path.is_file():
            prof = json.loads(prof_path.read_text(encoding="utf-8"))
            provided = a._provided_options
            if "--vram-cap" not in provided:
                a.vram_cap = int(prof["max_total_vram_mib"])
            if "--idle-cap" not in provided:
                a.idle_cap = int(prof["max_idle_vram_mib"])
            if "--min-admission-ram-gib" not in provided:
                a.min_admission_ram_gib = int(prof["min_admission_ram_gib"])
            if "--hard-min-ram-gib" not in provided:
                a.hard_min_ram_gib = int(prof["hard_min_ram_gib"])
            if a.op in ("expert", "generate", "export"):
                if "--cert-envs" not in provided:
                    a.cert_envs = int(prof["num_cert_envs"])
                if "--render-envs" not in provided:
                    a.render_envs = int(prof["num_render_envs"])
                if "--workers" not in provided:
                    a.workers = int(prof["cpu_workers"])
                if "--wall" not in provided:
                    a.wall = int(prof["wall_s"])
            elif a.op == "train":
                if "--workers" not in provided:
                    a.workers = int(prof["cpu_workers"])
                if a.profile == "laptop_8gb" and "--phys-batch" not in provided:
                    a.phys_batch = 8
                if "--wall" not in provided:
                    a.wall = int(prof["wall_s"])
            elif a.op == "view":
                if "--wall" not in provided:
                    a.wall = min(int(prof["wall_s"]), 300)
            elif a.op == "evaluate":
                if "--num-envs" not in provided:
                    a.num_envs = int(prof["num_cert_envs"])
                if "--wall" not in provided:
                    a.wall = int(prof["wall_s"])
    if a.op == "list":
        for key, (tid, desc, scope) in TASKS.items():
            print(f"{key:9} {tid}\n  {desc}\n  {scope}")
        return 0
    if a.op == "studio":
        runs_dirs = [Path(path(d)) for d in (a.runs_dir or [ROOT / "results"])]
        videos_dirs = [Path(path(d)) for d in (a.videos_dir or [ROOT / "assets/media/eval"])]
        if a.dry_run:
            print(
                json.dumps(
                    {
                        "op": "studio",
                        "version": "3.0",
                        "read_only": True,
                        "gpu_touched": False,
                        "host": a.host,
                        "port": a.port,
                        "url": f"http://{a.host}:{a.port}",
                        "runs_dirs": [str(p) for p in runs_dirs],
                        "videos_dirs": [str(p) for p in videos_dirs],
                        "export_html": str(path(a.export_html)) if a.export_html else None,
                    },
                    indent=2,
                )
            )
            return 0
        src_path = str(ROOT / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
        from bimanual_so101.studio import StudioState, create_server, export_standalone_html

        if a.export_html is not None:
            st = StudioState(runs_dirs, videos_dirs, host=a.host, port=a.port)
            locked = st.filter_runs(locked40_only=True)
            doc = export_standalone_html(
                locked,
                sources={
                    "runs_dirs": [str(p) for p in runs_dirs],
                    "videos_dirs": [str(p) for p in videos_dirs],
                },
            )
            out_fp = Path(path(a.export_html))
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            out_fp.write_text(doc, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "ok": True,
                        "exported_html": str(out_fp),
                        "locked40_count": len(locked),
                        "bytes": len(doc.encode("utf-8")),
                        "gpu_touched": False,
                    },
                    indent=2,
                )
            )
            return 0

        srv, st = create_server(runs_dirs, videos_dirs, host=a.host, port=a.port)
        info = st.sources_payload()
        print(f"SO-101 Eval Studio v3 (read-only) — {info['locked40_count']} locked40 runs loaded", flush=True)
        print(f"  Local URL:  {info['local_url']}", flush=True)
        if info.get("lan_url"):
            print(f"  LAN URL:    {info['lan_url']}", flush=True)
        print(f"  runs_dir:   {info['active_runs_dir']}", flush=True)
        print(f"  videos_dir: {info['active_videos_dir']}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0
    try:
        need(a.explicit_go == a.execute, "--execute and --explicit-go must be supplied together")
        if a.task != "box":
            need(not any(getattr(a, k, None) for k in ("box_source", "robot_asset_root", "code_sha", "owner_sha")), "Box-only options cannot be used for a different task")
        if a.out is not None:
            need(not a.out.exists(), "Use a fresh --out path")
        maker = {"view": make_view, "expert": make_generation, "generate": make_generation, "export": make_export, "train": make_train, "evaluate": make_evaluate}[a.op]
        q = maker(a)
        for k in ("check", "execute"):
            cmd = q[k]
            if cmd:
                cuda_val = "0" if k == "execute" and q["execute_gpu"] else "''"
                q[k + "_shell"] = f"CUDA_VISIBLE_DEVICES={cuda_val} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH={shlex.quote(str(ROOT / 'src'))} " + shlex.join(cmd)
        print(json.dumps(q, indent=2), file=sys.stderr if a.check or a.execute else sys.stdout, flush=True)
        if not (a.check or a.execute):
            return 0
        cmd = q["execute" if a.execute else "check"]
        need(cmd is not None, q.get("execute_blocker") or "No executable command available for this route")
        need(Path(cmd[0]).is_file(), "Selected --python executable missing")
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="0" if a.execute and q["execute_gpu"] else "",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONPATH=str(ROOT / "src"),
            PYTHONDONTWRITEBYTECODE="1",
        )
        os.chdir(ROOT)
        if os.name == "nt":
            return int(subprocess.run(cmd, env=env, cwd=str(ROOT), check=False).returncode)
        os.execve(cmd[0], cmd, env)
    except (Held, KeyError, ValueError, OSError) as e:
        print("HOLD: " + str(e), file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
