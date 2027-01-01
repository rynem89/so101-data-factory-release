"""Validate results JSON invariants and all standalone CLI dry-runs from isolated checkout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from bimanual_so101.evaluation.results_schema import (
    load_and_validate_all_results,
    render_headline_markdown_table,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*cmd_args: str) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    return subprocess.run(
        [sys.executable, *cmd_args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
    )


def test_results_schema_and_headline_values() -> None:
    report = load_and_validate_all_results()
    assert report["valid"] is True, f"Result validation failed: {report['errors']}"
    assert report["file_count"] == 7
    md = render_headline_markdown_table(report["records"])
    assert "Cosmos3-Edge R32 36K EMA (best)" in md
    assert "34/40 (85.0%)" in md
    assert "Diffusion 28K EMA (best)" in md
    assert "28/40 (70.0%)" in md
    assert "SmolVLA 32K EMA (best)" in md
    assert "26/40 (65.0%)" in md
    assert "ACT Adaptive v2 1.792M EMA (dev8-selected)" in md
    assert "20/40 (50.0%)" in md
    assert "X-VLA auto 3K (48K draws; 8K dev4 3/4)" in md
    assert "16/40 (40.0%)" in md
    assert "ACT 32K (dev4-selected, H8)" in md
    assert "0/40 (0.0%)" in md


def test_all_cli_dry_runs_succeed_on_cpu() -> None:
    cmds = [
        ("scripts/check_env.py",),
        ("scripts/prepare_robot_assets.py",),
        ("scripts/plan_environment.py", "--num-envs", "1"),
        ("scripts/readback_physx_hulls_kit.py", "--help"),
        ("scripts/generate_schedulegen_demos.py", "--count-per-category", "1", "--cpu-workers", "2", "--dry-run"),
        ("scripts/run_two_stage_factory.py", "--mode", "plan_only", "--clean100-manifest", "--cpu-workers", "2"),
        ("scripts/train_diffusion.py", "--stage", "tail_32k", "--dry-run"),
        ("scripts/train_diffusion.py", "--cpu-proof-tail"),
        ("scripts/train_act.py", "--dry-run"),
        ("scripts/train_act.py", "--start", "8000", "--target", "16000", "--resume", "dummy", "--dry-run"),
        ("scripts/select_act_locked40.py", "--help"),
        ("scripts/ingest_act_locked40.py", "--help"),
        ("scripts/eval_closed_loop.py", "--split", "locked40", "--plan-only"),
        ("scripts/validate_results.py",),
        ("scripts/serve_policy.py", "--help"),
        ("scripts/verify_dataset.py", "--help"),
    ]
    for args in cmds:
        proc = _run_cli(*args)
        assert proc.returncode == 0, f"CLI {args} failed ({proc.returncode}):\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"

    chk = json.loads(_run_cli("scripts/check_env.py").stdout)
    assert chk["ok"] is True
    assert chk["clean100_manifest"]["total_episodes"] == 100
    assert chk["clean100_manifest"]["total_frames"] == 82_527
    assert chk["seed_splits"]["disjoint"] is True

    # Bytecode compile check across src/, scripts/, tests/ (no .pyc written when PYTHONDONTWRITEBYTECODE=1)
    comp = _run_cli("-m", "compileall", "-q", "src", "scripts", "tests")
    assert comp.returncode == 0, f"compileall failed:\n{comp.stdout}\n{comp.stderr}"


def test_generate_schedulegen_cli_cpu_single_category() -> None:
    proc = _run_cli(
        "scripts/generate_schedulegen_demos.py",
        "--categories",
        "cat1_normal",
        "--count-per-category",
        "1",
        "--cpu-workers",
        "2",
    )
    assert proc.returncode == 0, f"generate_schedulegen_demos failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["planned_count"] == 1
    assert payload["failed_count"] == 0


def test_official_act_locked40_cli_requires_selection_before_live_gpu_gate() -> None:
    proc = _run_cli("scripts/eval_closed_loop.py", "--split", "locked40",
                    "--policy-type", "act", "--execute", "--explicit-go")
    assert proc.returncode != 0
    assert "Official ACT locked40 requires --act-selection" in proc.stderr


def test_act_ingestion_metrics_separate_rw_retreat_and_strict() -> None:
    import importlib.util
    import pytest
    spec = importlib.util.spec_from_file_location("ingest_act_test", REPO_ROOT / "scripts" / "ingest_act_locked40.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [{"seed": seed, "randomized": i >= 20, "strict900_crosscheck_passed": i == 0,
             "strict_passed": i < 2, "real_world_passed": i in (0, 2, 21),
             "retreat_bonus": i == 21, "rw_stages": {"retreat_bonus": i == 21}}
            for i, seed in enumerate(mod.LOCKED)]
    m = mod.metrics(rows)
    assert m["rw_retreat"] == {"passed": 1, "nominal": 0, "random": 1}
    assert m["rw_basket"]["passed"] == 3
    assert m["strict1050"]["passed"] == 2
    with pytest.raises(ValueError, match="exact ordered"):
        mod.metrics(rows[:-1])
    rows[0]["retreat_bonus"] = True
    with pytest.raises(ValueError, match="canonical RW retreat mismatch"):
        mod.metrics(rows)


def test_expert_reference_certification_is_not_policy_benchmark() -> None:
    e = json.loads((REPO_ROOT / "manifests/expert_reference_evidence.json").read_text())
    c = e["source_stage1_physical_certification"]
    batches = [c["first_factory"], c["additional_factory"]]
    assert sum(x["physical_attempted"] for x in batches) == c["combined_unique_category_seed_physical_attempts"] == 220
    assert sum(x["physical_accepted_strict_and_relaxed_no_guard"] for x in batches) == c["combined_accepted"] == 218
    assert sum(x["normal_attempted"] for x in batches) == c["combined_normal_attempts"] == 128
    assert sum(x["normal_accepted"] for x in batches) == c["combined_normal_accepted"] == 128
    assert len(c["rejected"]) == 2 and c["dart_applied_ticks"] == 0
    assert c["is_independent_policy_benchmark"] is False
    curated = e["curated_library"]
    assert sum(curated["category_counts"].values()) == curated["selected_accepted_episodes"] == 200
    assert curated["normal_training_selected"] + curated["normal_reserved"] == curated["category_counts"]["cat1_normal"]
    assert curated["selected_is_success_filtered"] and curated["matched_locked40_seed_overlap"] == 0
    assert e["scripted_expert_matched_locked40"]["score"] is None
    v = e["separate_privileged_state_learned_reference"]
    assert v["nominal"] + v["random"] == v["strict1050"] == v["rw1050_retreat"] == 39
    assert v["not_scripted_expert"] and v["not_camera_policy"] and v["not_rl"]


def test_fresh_custom_factory_seed_controls() -> None:
    proc = _run_cli("scripts/run_two_stage_factory.py", "--mode", "plan_only", "--categories",
                    "cat1_normal", "--count-per-category", "2", "--seed-base", "980501", "--cpu-workers", "2")
    assert proc.returncode == 0
    plan = json.loads(proc.stdout)
    assert plan["target"]["category_seeds"] == {"cat1_normal": [980501, 980502]}
    assert plan["skill_source"] == "built_in_synthetic_templates"


def test_kit_mesh_basis_math_is_cpu_only() -> None:
    import importlib.util
    import numpy as np
    import pytest
    spec = importlib.util.spec_from_file_location("kit_readback_test", REPO_ROOT / "scripts" / "readback_physx_hulls_kit.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    verts = np.array([[x,y,z] for x in (-.02,.02) for y in (-.02,.02) for z in (-.02,.02)])
    mat = np.eye(4); mat[3,0]=.1
    assert m.verify_mesh_local_basis(verts, verts, mat)["max_mesh_local_support_error_m"] == 0
    with pytest.raises(ValueError, match="basis not proven"):
        m.verify_mesh_local_basis(verts + [.1,0,0], verts, mat)


def test_hf_pin_validator_detects_cross_repo_sha_swap(tmp_path: Path) -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("validate_docs_test", REPO_ROOT / "scripts" / "validate_docs_and_cli.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    sha_a = "a" * 40
    sha_b = "b" * 40
    live = {"so101-newton-assets": sha_a, "so101-newton-act-clean100-ema": sha_b}

    (tmp_path / "results").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "results" / "r.json").write_text(
        json.dumps({"hf_repo": "https://huggingface.co/rynem8/so101-newton-act-clean100-ema", "hf_revision": sha_a}),
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        f"Bootstrap `rynem8/so101-newton-assets@{sha_b}` and [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) (`{sha_a[:12]}`)\n",
        encoding="utf-8",
    )
    issues = mod.verify_hf_pins_against_map(tmp_path, live)
    assert len(issues) >= 3, f"Expected per-repo swap mismatches, got: {issues}"
    assert any("hf_revision mismatch for so101-newton-act-clean100-ema" in x for x in issues)
    assert any("so101-newton-assets@" in x for x in issues)
    assert any("so101-newton-act-clean100-ema pinned" in x for x in issues)

    # Matching per-repo SHAs pass cleanly.
    (tmp_path / "results" / "r.json").write_text(
        json.dumps({"hf_repo": "https://huggingface.co/rynem8/so101-newton-act-clean100-ema", "hf_revision": sha_b}),
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        f"Bootstrap `rynem8/so101-newton-assets@{sha_a}` and [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) (`{sha_b[:12]}`)\n",
        encoding="utf-8",
    )
    assert mod.verify_hf_pins_against_map(tmp_path, live) == []
