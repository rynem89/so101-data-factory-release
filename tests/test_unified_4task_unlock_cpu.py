"""CPU unit tests verifying the unlocked 4-rigid-task workflow, multi-seed planning, media, and metadata."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from bimanual_so101.data import multicolor_relay_runtime as mrr
from bimanual_so101.factory.handled_box.bundle import DYN, PHASES
from bimanual_so101.factory.handled_box.planner import (
    INNER_CAVITY_HALF_XY,
    MIN_NUT_SEPARATION_M,
    plan_handled_box_from_arrays,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FACTORY_PY = REPO_ROOT / "scripts/factory.py"
TWO_STAGE_PY = REPO_ROOT / "scripts/run_two_stage_factory.py"
EVAL_COSMOS_PY = REPO_ROOT / "scripts/eval_cosmos_portable.py"


def _run_py(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    from bimanual_so101.core.paths import build_safe_subprocess_env

    env = build_safe_subprocess_env(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_pyproject_metadata_is_so101_data_factory() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "so101-data-factory"
    desc = data["project"]["description"].lower()
    for token in ("handover", "stack", "sorting", "box"):
        assert token in desc


def test_all_four_task_media_assets_present_and_under_1mib() -> None:
    for task in ("handover", "stack", "sorting", "box"):
        tdir = REPO_ROOT / "assets/media" / task
        for name in ("perspective.png", "cameras_3view.png", "demo.gif"):
            fp = tdir / name
            assert fp.is_file(), f"Missing media asset: {fp}"
            size = fp.stat().st_size
            assert 1000 < size <= 1_048_576, f"Invalid size for {fp}: {size}"


def test_factory_cli_four_task_view_expert_generate_export_train(tmp_path: Path) -> None:
    # List has strictly 4 rigid tasks.
    p_list = _run_py(FACTORY_PY, "list")
    assert p_list.returncode == 0
    for task in ("handover", "stack", "sorting", "box"):
        assert task in p_list.stdout
    assert len([ln for ln in p_list.stdout.splitlines() if ln and not ln.startswith(" ")]) == 4

    # View supports all 4 tasks & all 4 cameras without manual --bundle-sha or --box-source.
    for task in ("handover", "stack", "sorting", "box"):
        for cam in ("perspective", "overview", "left_wrist", "right_wrist"):
            pv = _run_py(FACTORY_PY, "view", "--task", task, "--view", cam, "--seed", "random", "--out", str(tmp_path / f"v_{task}_{cam}"))
            assert pv.returncode == 0, pv.stderr
            doc = json.loads(pv.stdout)
            assert doc["check"] is not None

    # Expert (1 demo) and generate (--count 10) succeed for all 4 tasks.
    for task in ("handover", "stack", "sorting", "box"):
        pe = _run_py(FACTORY_PY, "expert", "--task", task, "--seed", "995100", "--out", str(tmp_path / f"e_{task}"))
        assert pe.returncode == 0, pe.stderr
        pg = _run_py(
            FACTORY_PY, "generate", "--task", task,
            "--count", "10", "--workers", "4", "--seed", "995200", "--render",
            "--out", str(tmp_path / f"g_{task}"),
        )
        assert pg.returncode == 0, pg.stderr
        doc = json.loads(pg.stdout)
        if task == "box":
            assert doc["check"][doc["check"].index("--count") + 1] == "10"
            assert "--export-lerobot" in doc["check"]
        else:
            assert doc["check"][doc["check"].index("--count-per-category") + 1] == "10"
            assert doc["execute"][doc["execute"].index("--mode") + 1] == "full" if doc["execute"] else True

    # Train --data-profile fresh allowed for ACT, Diffusion, and Cosmos across all 4 tasks (including box!).
    task_map = {
        "handover": "cube_handover_v1",
        "stack": "cooperative_stack_bimanual_v1",
        "sorting": "multicolor_cube_sort_v1",
        "box": "handled_loaded_box_source_v1",
    }
    import hashlib

    for task, tid in task_map.items():
        parent = tmp_path / f"ds_{task}"
        ds = parent / "lerobot_v3_dataset"
        ds.mkdir(parents=True)
        for rel in ("meta/info.json", "meta/stats.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet"):
            f = ds / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"ok")
        mf_data = {
            p.relative_to(ds).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in ds.rglob("*") if p.is_file()
        }
        mf = parent / "sha256_manifest.json"
        mf.write_text(json.dumps(mf_data))
        mf_sha = hashlib.sha256(mf.read_bytes()).hexdigest()
        if task == "box":
            (parent / "source_export_receipt.json").write_text(json.dumps({"task_id": tid}))
        else:
            (parent / "dataset_manifest.json").write_text(json.dumps({"task_id": tid}))
            (parent / "stage2_causal_36d_receipt.json").write_text(json.dumps({"ok": True}))
        bb = tmp_path / f"bb_{task}.pth"
        bb.write_bytes(b"stub")

        for model in ("act", "diffusion"):
            pt = _run_py(
                FACTORY_PY, "train", "--task", task, "--model", model, "--data-profile", "fresh",
                "--dataset", str(ds), "--manifest", str(mf), "--manifest-sha", mf_sha,
                "--backbone", str(bb), "--out", str(tmp_path / f"tr_{task}_{model}"),
            )
            assert pt.returncode == 0, f"{task}/{model}: {pt.stderr}"
        pc = _run_py(
            FACTORY_PY, "train", "--task", task, "--model", "cosmos", "--data-profile", "fresh",
            "--dataset", str(ds), "--manifest", str(mf), "--manifest-sha", mf_sha,
            "--hub-cache", str(tmp_path), "--updates", "1000", "--save-every-applied", "500",
            "--out", str(tmp_path / f"tr_{task}_cosmos"),
        )
        assert pc.returncode == 0, f"{task}/cosmos: {pc.stderr}"


def test_two_stage_factory_plan_only_multi_seed_stack_and_sorting(tmp_path: Path) -> None:
    for task_id in ("cooperative_stack_bimanual_v1", "multicolor_cube_sort_v1"):
        p = _run_py(
            TWO_STAGE_PY, "--mode", "plan_only", "--task", task_id,
            "--categories", "cat1_normal", "--count-per-category", "10",
            "--seed-base", "997500", "--cpu-workers", "4",
            "--num-cert-envs", "1", "--num-render-envs", "1",
            "--out-dir", str(tmp_path / task_id),
        )
        assert p.returncode == 0, f"{task_id}: {p.stderr}\n{p.stdout}"
        doc = json.loads(p.stdout)
        assert doc["task_id"] == task_id
        assert doc["target"]["count_per_category"] == 10


def test_multicolor_relay_accepts_arbitrary_valid_seed(tmp_path: Path) -> None:
    assert not hasattr(mrr, "REVIEWED_PREFIXES")
    traj = np.zeros((100, 12), dtype=np.float64)
    npz_p = tmp_path / "case.npz"
    np.savez_compressed(npz_p, joint_targets_12d=traj)
    c2b = {"RedCube": "BinCenter", "BlueCube": "BinRight", "GreenCube": "BinLeft"}
    plan = {
        "seed": 997421,
        "task_id": "multicolor_cube_sort_v1",
        "generator_id": "multicolor_cross_arm_ik_v1",
        "cpu_gates_passed": True,
        "eligible": True,
        "num_steps": 100,
        "applied_overrides": {"color_to_bin": c2b},
        "scene_params": {
            "color_to_bin": c2b,
            "color_match_contract": "same_color_platform_v1",
            "bin_colors_rgb": {"BinCenter": [0.85, 0.12, 0.12], "BinRight": [0.14, 0.38, 0.88], "BinLeft": [0.14, 0.72, 0.22]},
            "prompt": "Match colors: Red->Center, Blue->Right, Green->Left",
            "bins_xy_usd": {"BinLeft": [-0.18, -0.05], "BinCenter": [0.0, -0.14], "BinRight": [0.18, -0.05]},
            "include_yellow_cube": False,
            "cross_arm_handovers": [{"cube": "GreenCube", "direction": "R->L", "donor_arm": "right", "receiver_arm": "left", "target_bin": "BinLeft"}],
        },
        "phase_events": {
            "released_RedCube": 10,
            "released_BlueCube": 20,
            "pre_pick_GreenCube": 25,
            "grasp_locked_GreenCube": 35,
            "lifted_GreenCube": 45,
            "handover_0_arrival": 60,
        },
    }
    json_p = tmp_path / "case.json"
    json_p.write_text(json.dumps(plan))
    case = {"seed": 997421, "json_path": str(json_p), "npz_path": str(npz_p)}
    out_plan, out_src, prefix = mrr.verify_supported_relay_prefix(case, traj=traj)
    assert out_plan["seed"] == 997421
    assert out_src.shape == (100, 12)
    assert prefix == 46

    # Negative: wrong event ordering still fails closed.
    plan["phase_events"]["lifted_GreenCube"] = 5
    json_p.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="event-derived donor prefix ordering"):
        mrr.verify_supported_relay_prefix(case, traj=traj)


def test_handled_box_multiseed_planner_bounds_and_nonoverlap() -> None:
    # Build synthetic canonical 21-body box + 20-nut state0 (5x4 grid inside inner cavity).
    state0: dict[str, np.ndarray] = {"Box": np.array([0.0, -0.15, 0.0, 1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)}
    xs = np.linspace(-0.08, 0.08, 5)
    ys = np.linspace(-0.174, -0.126, 4)
    idx = 0
    for x in xs:
        for y in ys:
            state0[f"Nut{idx}"] = np.array([x, y, 0.011, 1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)
            idx += 1
    assert set(state0) == set(DYN)

    home = np.tile([0.0, -1.58, 1.46, 1.1, 0.0, 0.0], 2)
    tapes = {p: np.tile(home, (10, 1)) for p in PHASES}

    # Seed 0 is exact canonical.
    ep0 = plan_handled_box_from_arrays(state0, tapes, seed=0)
    assert ep0["randomized"] is False
    assert np.array_equal(ep0["start_pos"], [0.0, -0.15, 0.0])

    # Seeds 1..10 are deterministic, distinct, bounded, and keep all 20 nuts non-overlapping inside cavity.
    seen_starts = set()
    for s in range(1, 11):
        ep = plan_handled_box_from_arrays(state0, tapes, seed=s)
        assert ep["randomized"] is True
        assert ep["max_step_rad"] <= 0.0205 + 1e-6
        seen_starts.add(tuple(np.round(ep["start_pos"], 6)))
        box_p = ep["state0"]["Box"][:3]
        assert abs(box_p[0]) <= 0.0101 and abs(box_p[1] + 0.15) <= 0.0101
        nuts = [ep["state0"][f"Nut{i}"][:3] for i in range(20)]
        # Verify pairwise separation and cavity bounds in box-local frame.
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_euler("z", ep["start_yaw_rad"])
        local = [rot.inv().apply(p - box_p) for p in nuts]
        for lp in local:
            assert abs(lp[0]) <= INNER_CAVITY_HALF_XY[0] + 1e-6
            assert abs(lp[1]) <= INNER_CAVITY_HALF_XY[1] + 1e-6
        for i in range(20):
            for j in range(i + 1, 20):
                assert np.linalg.norm(local[i][:2] - local[j][:2]) >= MIN_NUT_SEPARATION_M - 1e-6
    assert len(seen_starts) == 10


def test_handled_box_planner_preserves_inter_tcp_span_across_lift_and_carry() -> None:
    """Regression test: per-tick Cartesian IK keeps bimanual handle span < 0.2 mm during lift/carry."""
    from bimanual_so101.factory.handled_box.bundle import HOME
    from bimanual_so101.schedulegen.kinematics import forward_kinematics, use_arm_layout

    state0: dict[str, np.ndarray] = {"Box": np.array([0.0, -0.15, 0.0, 1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)}
    xs = np.linspace(-0.08, 0.08, 5)
    ys = np.linspace(-0.174, -0.126, 4)
    idx = 0
    for x in xs:
        for y in ys:
            state0[f"Nut{idx}"] = np.array([x, y, 0.011, 1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)
            idx += 1

    # Varying smooth trajectory starting at HOME mimicking close -> lift -> carry.
    q_home = np.asarray(HOME, dtype=np.float64).reshape(12)
    q_low = q_home + np.array([0.0, 0.78, -0.56, 0.0, 0.0, 0.1, 0.0, 0.78, -0.56, 0.0, 0.0, 0.1], dtype=float)
    q_high = q_low + np.array([0.1, 0.35, -0.45, -0.25, 0.0, 0.0, -0.1, 0.35, -0.45, -0.25, 0.0, 0.0], dtype=float)
    a_app = np.linspace(0.0, 1.0, 80)[:, None]
    a_lift = np.linspace(0.0, 1.0, 60)[:, None]
    tapes = {
        "approach": (1.0 - a_app) * q_home + a_app * q_low,
        "descend": np.tile(q_low, (20, 1)),
        "close": np.tile(q_low, (10, 1)),
        "lift": (1.0 - a_lift) * q_low + a_lift * q_high,
        "carry": (1.0 - a_lift) * q_high + a_lift * q_low,
        "lower": np.tile(q_low, (10, 1)),
        "release": np.tile(q_low, (10, 1)),
        "retreat": np.tile(q_low, (10, 1)),
        "home": np.tile(q_low, (10, 1)),
    }
    assert set(tapes) == set(PHASES)

    ep = plan_handled_box_from_arrays(state0, tapes, seed=1)
    assert ep["max_step_rad"] <= 0.0205 + 1e-6
    with use_arm_layout("tabletop_parallel_v1"):
        for p in ("descend", "close", "lift", "carry"):
            max_span_err_mm = 0.0
            max_dz_err_mm = 0.0
            for qb, qp in zip(tapes[p], ep["tapes"][p]):
                fL_b = forward_kinematics(qb[:5], "left").T_tcp[:3, 3]
                fR_b = forward_kinematics(qb[6:11], "right").T_tcp[:3, 3]
                fL_p = forward_kinematics(qp[:5], "left").T_tcp[:3, 3]
                fR_p = forward_kinematics(qp[6:11], "right").T_tcp[:3, 3]
                max_span_err_mm = max(
                    max_span_err_mm,
                    abs(float(np.linalg.norm(fR_p - fL_p) - np.linalg.norm(fR_b - fL_b))) * 1000.0,
                )
                max_dz_err_mm = max(
                    max_dz_err_mm,
                    abs(float((fR_p[2] - fL_p[2]) - (fR_b[2] - fL_b[2]))) * 1000.0,
                )
            assert max_span_err_mm < 0.20, f"{p}: span error {max_span_err_mm:.4f} mm >= 0.20 mm"
            assert max_dz_err_mm < 0.20, f"{p}: dz error {max_dz_err_mm:.4f} mm >= 0.20 mm"


def test_run_two_stage_factory_autobundle_kwargs_match_contract() -> None:
    """Regression test: auto-bundle call in run_two_stage_factory.py matches build_factory_job_spec."""
    import ast
    import inspect
    from bimanual_so101.factory.contracts import build_factory_job_spec

    sig = inspect.signature(build_factory_job_spec)
    allowed = set(sig.parameters.keys())
    required = {
        name for name, param in sig.parameters.items() if param.default is inspect.Parameter.empty
    }
    tree = ast.parse(TWO_STAGE_PY.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_factory_job_spec"
    ]
    assert len(calls) >= 1
    for call in calls:
        passed = {kw.arg for kw in call.keywords if kw.arg is not None}
        unexpected = passed - allowed
        missing = required - passed
        assert not unexpected, f"Unexpected kwargs in build_factory_job_spec call: {unexpected}"
        assert not missing, f"Missing required kwargs in build_factory_job_spec call: {missing}"


def test_cosmos_portable_eval_locked40_contract() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import eval_cosmos_portable as ecp
    finally:
        if str(REPO_ROOT / "scripts") in sys.path:
            sys.path.remove(str(REPO_ROOT / "scripts"))

    seeds40 = ecp.resolve_split_seeds("locked40")
    assert len(seeds40) == 40
    assert seeds40[:20] == list(range(5000, 5020))
    assert seeds40[20:] == list(range(5100, 5120))
    assert ecp.SPLIT_WALL_S["locked40"] == 3600
    assert len(ecp.resolve_split_seeds("dev8")) == 8
    assert len(ecp.resolve_split_seeds("dev4")) == 4
