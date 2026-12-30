"""CPU-only tests for bimanual cube sorting, Mimic SE(3) retargeting, cloth pinch report, and YAML configs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bimanual_so101.core.paths import REPO_ROOT
from bimanual_so101.factory import (
    MIMIC_SYNTHETIC_PROVENANCE_KIND,
    MimicSE3RetargetCPUGenerator,
    MimicSourceDemo,
    canonical_so101_embodiment,
    evaluate_factory_config,
    extract_synthetic_reference_demo,
    get_generator,
    get_task_spec,
    interpolate_se3_poses,
    load_factory_config,
    plan_task_episodes,
    retarget_subtask_se3,
    select_nearest_source_subtask,
    validate_task_scene_overrides,
    verify_isaaclab_mimic_cpu_datagen_contract,
)


CLI_FACTORY = REPO_ROOT / "scripts" / "so101_factory.py"
EXAMPLES_DIR = REPO_ROOT / "configs" / "factory" / "examples"


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI_FACTORY), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_bimanual_cube_sort_multi_seed_workers_and_overrides_cpu() -> None:
    task = get_task_spec("bimanual_cube_sort_v1")
    emb = canonical_so101_embodiment()
    for cat in ("nominal", "randomized"):
        res = plan_task_episodes(task, emb, [985300, 985301], category=cat, cpu_workers=2)
        assert res["ok"] is True, res
        assert res["execution_mode"] == "process_pool" and res["effective_cpu_workers"] == 2
        assert res["stage1_handoff_supported"] is True and res["physical_certification"] is False
        for ep in res["episodes"]:
            assert ep["num_steps"] <= task.max_plan_steps == 650
            assert ep["cpu_gates_passed"] is True and ep["eligible"] is True
            assert ep["scene_params"]["objects_init_xyzw"].keys() == {"RedCubeLeft", "BlueCubeRight"}

    seq = plan_task_episodes(task, emb, [985300, 985301], category="randomized", cpu_workers=1)
    par = plan_task_episodes(task, emb, [985300, 985301], category="randomized", cpu_workers=2)
    assert [e["scene_digest"] for e in seq["episodes"]] == [e["scene_digest"] for e in par["episodes"]]

    gen = get_generator("bimanual_ik_spline_v1")
    base = gen.plan_episode(task, emb, 985310, category="nominal")
    ov = gen.plan_episode(task, emb, 985310, category="nominal", scene_overrides={"left_cube_yaw_deg": 12.0})
    assert ov.scene_digest != base.scene_digest
    assert ov.qualification_status == "unqualified"

    with pytest.raises(ValueError, match="Unknown scene_overrides"):
        validate_task_scene_overrides("bimanual_cube_sort_v1", {"bad_key": 1})
    with pytest.raises(ValueError, match="out of bounds"):
        validate_task_scene_overrides("bimanual_cube_sort_v1", {"left_cube_xy_usd": [0.5, 0.0]})


def test_mimic_se3_retarget_adapter_and_blocked_contracts_cpu(tmp_path: Path) -> None:
    # 1. Exact SE(3) math identity & SLERP orthonormality.
    t_obj = np.eye(4, dtype=np.float64)
    t_obj[:3, 3] = [-0.34, -0.04, 0.02]
    t_eef = np.array([np.eye(4), np.eye(4)], dtype=np.float64)
    t_eef[0, :3, 3] = [-0.34, -0.04, 0.11]
    t_eef[1, :3, 3] = [-0.34, -0.04, 0.03]
    assert np.allclose(retarget_subtask_se3(t_eef, t_obj, t_obj), t_eef, atol=1e-9)

    t_b = np.eye(4, dtype=np.float64)
    t_b[:3, 3] = [-0.19, -0.04, 0.12]
    interp = interpolate_se3_poses(t_eef[0], t_b, 5)
    assert interp.shape == (5, 4, 4)
    for mat in interp:
        assert np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3), atol=1e-6)

    # 2. Synthetic reference extraction, JSON save/load SHA check, nearest-neighbor, and retarget planning.
    emb = canonical_so101_embodiment()
    for task_id, seed in (("cube_stack_v1", 985410), ("bimanual_cube_sort_v1", 985420)):
        task = get_task_spec(task_id)
        demo = extract_synthetic_reference_demo(task_id, emb)
        assert demo.provenance_kind == MIMIC_SYNTHETIC_PROVENANCE_KIND
        demo_p, demo_sha = demo.save_json(tmp_path / f"{task_id}_ref.json")
        loaded = MimicSourceDemo.load(demo_p, expected_sha256=demo_sha)
        assert loaded.demo_id == demo.demo_id
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            MimicSourceDemo.load(demo_p, expected_sha256="0" * 64)
        _, seg = select_nearest_source_subtask([loaded], loaded.object_poses_init_se3, 0)
        assert seg.name

        gen = MimicSE3RetargetCPUGenerator(source_demo_path=demo_p)
        art = gen.plan_episode(task, emb, seed, category="randomized")
        assert art.cpu_gates_passed is True and art.eligible is True
        assert art.stage1_handoff_supported is True
        assert art.scene_params["reference_demo_provenance"] == MIMIC_SYNTHETIC_PROVENANCE_KIND
        assert art.scene_params["reference_demo_sha256"] == demo_sha

    # Wrong-task source demo must fail closed.
    stack_demo_p = tmp_path / "cube_stack_v1_ref.json"
    with pytest.raises(ValueError, match="task_id"):
        MimicSE3RetargetCPUGenerator(source_demo_path=stack_demo_p).plan_episode(
            get_task_spec("bimanual_cube_sort_v1"), emb, 985430
        )

    # 3. External adapters stay strictly blocked; Isaac Lab Mimic probe reports PoseUtils bug & no cuRobo.
    for blocked_id in ("isaaclab_mimic_adapter", "skillgen_curobo_adapter", "robotwin_mllm_adapter"):
        assert get_generator(blocked_id).qualification.status == "blocked"
    probe = verify_isaaclab_mimic_cpu_datagen_contract()
    assert probe["gpu_touched"] is False
    assert probe["curobo_installed"] is False
    assert probe["isaaclab_mimic_installed"] is True
    assert "get_delta_object_pose" in probe["pose_utils_missing_attrs"]
    assert "add_uniform_noise_to_pose" in probe["pose_utils_missing_attrs"]


def test_legacy_cloth_unavailable_cpu() -> None:
    cloth = get_task_spec("cloth_half_fold_v0")
    assert cloth.qualification.status == "unqualified"
    assert any("EXCLUDED FROM PUBLIC RELEASE" in b for b in cloth.qualification.blockers)
    gen = get_generator("soft_mimic_bilinear_v0")
    assert gen.qualification.status == "blocked"
    with pytest.raises(NotImplementedError,match="EXCLUDED"):
        gen.plan_episode(cloth,canonical_so101_embodiment(),985110)

def test_example_yaml_configs_and_negative_config_probes_cpu(tmp_path: Path) -> None:
    expected_yamls = (
        "cube_handover_canonical.yaml",
        "cube_stack_n1.yaml",
        "bimanual_cube_sort_n1.yaml",
        "cube_stack_mimic_retarget_cpu.yaml",
        "cooperative_stack_cpu_hold.yaml",
    )
    for name in expected_yamls:
        yp = EXAMPLES_DIR / name
        if not yp.is_file(): yp=EXAMPLES_DIR.parent/"internal_diagnostics"/name
        assert yp.is_file(), f"Missing example config: {yp}"
        proc = _cli("validate-config", "--config", str(yp), "--check-native-scene", "--json")
        assert proc.returncode == 0, f"{name}: {proc.stdout}\n{proc.stderr}"
        doc = json.loads(proc.stdout)
        assert doc["ok"] is True and doc["native_scene_check"]["ok"] is True and doc["gpu_touched"] is False

    # Negative 1: duplicate YAML key rejected.
    dup = tmp_path / "dup.yaml"
    dup.write_text("schema_version: so101_factory_config_v1\ntask_id: cube_stack_v1\ntask_id: cube_handover_v1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_factory_config(dup)

    # Negative 2: unknown key rejected.
    unk = tmp_path / "unk.yaml"
    unk.write_text("schema_version: so101_factory_config_v1\ntask_id: cube_stack_v1\nnot_a_real_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_factory_config(unk)

    # Negative 3: cloth on rigid ov_physx fails closed.
    bad_cloth = tmp_path / "cloth_physx.yaml"
    bad_cloth.write_text(
        "schema_version: so101_factory_config_v1\ntask_id: cloth_half_fold_v0\n"
        "profile_id: canonical_n1\nphysics_backend: ov_physx\nrenderer_variant: ovrtx_pathtraced\n"
        "allow_unqualified: true\n",
        encoding="utf-8",
    )
    rep = evaluate_factory_config(load_factory_config(bad_cloth), check_native_scene=True)
    assert rep["ok"] is False and rep["native_scene_check"]["ok"] is False

    # Negative 4: cloth on newton_optix with cameras fails closed.
    bad_optix = tmp_path / "cloth_optix.yaml"
    bad_optix.write_text(
        "schema_version: so101_factory_config_v1\ntask_id: cloth_half_fold_v0\n"
        "profile_id: canonical_n1\nphysics_backend: newton_mjwarp\nrenderer_variant: newton_optix\n"
        "allow_unqualified: true\n",
        encoding="utf-8",
    )
    rep_optix = evaluate_factory_config(load_factory_config(bad_optix), check_native_scene=True)
    assert rep_optix["ok"] is False and rep_optix["native_scene_check"]["ok"] is False
