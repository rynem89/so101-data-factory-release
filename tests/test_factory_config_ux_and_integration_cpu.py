"""Integration and UX regression tests for configurable CLI options, init-config, and cooperative CPU HOLD."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bimanual_so101.core.paths import REPO_ROOT
from bimanual_so101.factory import evaluate_factory_config, load_factory_config

CLI_FACTORY = REPO_ROOT / "scripts" / "so101_factory.py"
CLI_TWO_STAGE = REPO_ROOT / "scripts" / "run_two_stage_factory.py"


def _cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_list_and_inspect_expose_configurable_presets_and_overrides() -> None:
    p_list = _cli(CLI_FACTORY, "list", "--json")
    assert p_list.returncode == 0, p_list.stdout + p_list.stderr
    doc = json.loads(p_list.stdout)

    task_ids = {t["task_id"] for t in doc["tasks"]}
    gen_ids = {g["generator_id"] for g in doc["generators"]}
    assert task_ids == {"cube_handover_v1", "cooperative_stack_bimanual_v1", "multicolor_cube_sort_v1", "handled_loaded_box_source_v1"}
    assert len(doc["task_families"]) == 4
    families = {f["family"]: f for f in doc["task_families"]}
    assert families["color_sorting"]["task_id"] == "multicolor_cube_sort_v1"
    assert families["color_sorting"]["guide"] == "docs/SUPPORTED_COLOR_RELAY.md"
    assert families["cooperative_three_cube_stack"]["status"] == "historical_native_verified_two_exact_sources"
    assert "bimanual_cube_sort_v1" in doc["legacy_compatibility"]
    assert "bimanual_cube_sort_n1.yaml" not in doc["example_configs"]
    assert next(x for x in doc["task_families"] if x["family"] == "loaded_box_transfer")["task_id"] == "handled_loaded_box_source_v1"
    assert "cooperative_sequential_ik_cpu_v0" not in gen_ids
    assert "m16_hybrid_legacy_overhead_v1" in doc["environment_profiles"]
    assert "tabletop_parallel_v1" in doc["arm_layout_presets"]
    assert "folded_home_v1" in doc["home_pose_presets"]
    assert "ego_human_torso_v2" in doc["overview_camera_presets"]
    assert "cooperative_stack_cpu_hold.yaml" not in doc["example_configs"]
    assert set(doc["task_override_keys"]) == task_ids
    assert all(set(g["supported_tasks"]) <= task_ids for g in doc["generators"])

    p_ins = _cli(
        CLI_FACTORY,
        "inspect",
        "--task",
        "cube_stack_v1",
        "--profile",
        "canonical_n1",
        "--overview-camera-preset",
        "exo_front_top_v2",
        "--allow-unqualified",
        "--json",
    )
    assert p_ins.returncode == 0, p_ins.stdout + p_ins.stderr
    ins = json.loads(p_ins.stdout)
    assert ins["overview_camera_preset"] == "exo_front_top_v2"
    assert "lift_height_m" in ins["allowed_override_keys"]
    assert "scripted_ik_spline_v1" in ins["compatible_generators"]
    assert "mimic_se3_retarget_cpu_v1" in ins["compatible_generators"]

    p_bad = _cli(
        CLI_FACTORY,
        "inspect",
        "--task",
        "cube_stack_v1",
        "--overview-camera-preset",
        "no_such_camera_preset",
        "--json",
    )
    assert p_bad.returncode == 4
    assert json.loads(p_bad.stdout)["status"] == "INVALID_INPUT"


@pytest.mark.sim_deps
def test_init_config_positive_and_negative_roundtrip_cpu(tmp_path: Path) -> None:
    # Positive 1: cube_stack_v1 YAML -> validate-config -> plan.
    stack_yaml = tmp_path / "custom_stack.yaml"
    p_init = _cli(
        CLI_FACTORY,
        "init-config",
        "--task",
        "cube_stack_v1",
        "--generator",
        "scripted_ik_spline_v1",
        "--profile",
        "canonical_n1",
        "--overview-camera-preset",
        "exo_front_top_v2",
        "--resolution",
        "256x256",
        "--seed-base",
        "1007650",
        "--override",
        "lift_height_m=0.115",
        "--allow-unqualified",
        "--out",
        str(stack_yaml),
        "--json",
    )
    assert p_init.returncode == 0, p_init.stdout + p_init.stderr
    init_doc = json.loads(p_init.stdout)
    assert init_doc["ok"] is True and init_doc["gpu_touched"] is False
    assert stack_yaml.is_file()
    joined_steps = "\n".join(init_doc["next_steps"])
    assert "--execute" not in joined_steps and "--explicit-go" not in joined_steps

    p_val = _cli(CLI_FACTORY, "validate-config", "--config", str(stack_yaml), "--check-native-scene", "--json")
    assert p_val.returncode == 0, p_val.stdout + p_val.stderr
    assert json.loads(p_val.stdout)["ok"] is True

    plan_dir = tmp_path / "custom_stack_plan"
    p_plan = _cli(CLI_FACTORY, "plan", "--config", str(stack_yaml), "--out-dir", str(plan_dir), "--json")
    assert p_plan.returncode == 0, p_plan.stdout + p_plan.stderr
    assert json.loads(p_plan.stdout)["ok"] is True

    # Positive 2: cooperative_stack_cpu_v0 auto-defaults to cpu_dev_only / none / none.
    coop_yaml = tmp_path / "custom_coop.yaml"
    p_coop = _cli(
        CLI_FACTORY,
        "init-config",
        "--task",
        "cooperative_stack_cpu_v0",
        "--seed-base",
        "1007660",
        "--override",
        "stack_target_xy_usd=[-0.039,-0.231]",
        "--allow-unqualified",
        "--out",
        str(coop_yaml),
        "--json",
    )
    assert p_coop.returncode == 0, p_coop.stdout + p_coop.stderr
    coop_doc = json.loads(p_coop.stdout)
    assert coop_doc["config"]["profile_id"] == "cpu_dev_only"
    assert coop_doc["config"]["physics_backend"] == "none"
    assert coop_doc["config"]["renderer_variant"] == "none"
    p_cval = _cli(CLI_FACTORY, "validate-config", "--config", str(coop_yaml), "--check-native-scene", "--json")
    assert p_cval.returncode == 0, p_cval.stdout + p_cval.stderr
    assert json.loads(p_cval.stdout)["native_scene_check"]["native_scene_implemented"] is False

    # Negative 1: refuse overwrite without --force.
    p_ovr = _cli(
        CLI_FACTORY,
        "init-config",
        "--task",
        "cube_stack_v1",
        "--allow-unqualified",
        "--out",
        str(stack_yaml),
        "--json",
    )
    assert p_ovr.returncode == 4

    # Negative 2..5: invalid backend / reserved seed / unknown override / count>20 never write file.
    for idx, extra in enumerate(
        (
            ("--task", "cooperative_stack_cpu_v0", "--profile", "canonical_n1", "--physics-backend", "ov_physx", "--allow-unqualified"),
            ("--task", "cube_stack_v1", "--seed-base", "5000", "--allow-unqualified"),
            ("--task", "cooperative_stack_cpu_v0", "--override", "bad_key=1", "--allow-unqualified"),
            ("--task", "cube_stack_v1", "--count", "25", "--allow-unqualified"),
        ),
        start=1,
    ):
        bad_out = tmp_path / f"bad_{idx}.yaml"
        proc = _cli(CLI_FACTORY, "init-config", *extra, "--out", str(bad_out), "--json")
        assert proc.returncode == 4, f"case {idx}: {proc.stdout}\n{proc.stderr}"
        assert not bad_out.exists(), f"case {idx} must not write file"


@pytest.mark.sim_deps
def test_cooperative_stack_hard_refused_in_two_stage_factory_and_native_scene_check(tmp_path: Path) -> None:
    p_two = _cli(CLI_TWO_STAGE, "--mode", "plan_only", "--task", "cooperative_stack_cpu_v0")
    assert p_two.returncode != 0

    cfg_path = tmp_path / "cooperative_stack_cpu_hold.yaml"
    cfg_path.write_text(
        "schema_version: so101_factory_config_v1\n"
        "task_id: cooperative_stack_cpu_v0\n"
        "profile_id: cpu_dev_only\n"
        "physics_backend: none\n"
        "renderer_variant: none\n"
        "category: nominal\n"
        "count: 1\n"
        "seed_base: 990500\n"
        "allow_unqualified: true\n",
        encoding="utf-8",
    )
    p_val = _cli(CLI_FACTORY, "validate-config", "--config", str(cfg_path), "--check-native-scene", "--json")
    assert p_val.returncode == 0, p_val.stdout + p_val.stderr
    vdoc = json.loads(p_val.stdout)
    assert vdoc["native_scene_check"]["native_scene_implemented"] is False

    cfg = load_factory_config(cfg_path)
    bad_cfg = type(cfg)(**{**cfg.to_dict(), "resolution_hw": (256, 256), "profile_id": "canonical_n1", "physics_backend": "ov_physx", "renderer_variant": "ovrtx_pathtraced"})
    rep = evaluate_factory_config(bad_cfg, check_native_scene=True)
    assert rep["ok"] is False
    assert rep["status"] == "HOLD"
    assert rep["native_scene_check"]["ok"] is False


@pytest.mark.sim_deps
def test_p0_custom_camera_poses_end_to_end_roundtrip_and_qualification_cpu(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from bimanual_so101.data import batched_factory as bf_mod
    from bimanual_so101.data.batched_factory import run_stage2_task_batched_render_and_export
    from bimanual_so101.factory import build_factory_job_spec, canonical_so101_embodiment, get_task_spec, load_and_verify_plan_bundles
    from tests.test_aa5403a_audit_p0_fixes_cpu import _sha256_file, _sign_synthetic_owner
    from tests.test_native_scenes_and_bridge_cpu import _build_synthetic_multi_object_fixture

    expected_cams = {"overview": {"focal_length_mm": 27.0, "pos_m": [0.05, 0.0, 0.65]}}
    custom_yaml = tmp_path / "custom_cam_stack.yaml"
    custom_yaml.write_text(
        "\n".join(
            [
                "schema_version: so101_factory_config_v1",
                "task_id: cube_stack_v1",
                "generator_id: scripted_ik_spline_v1",
                "profile_id: canonical_n1",
                "physics_backend: ov_physx",
                "renderer_variant: ovrtx_pathtraced",
                "resolution_hw: [480, 480]",
                "custom_camera_poses:",
                "  overview:",
                "    pos_m: [0.05, 0, 0.65]",
                "    focal_length_mm: 27",
                "seed_base: 1007700",
                "count: 1",
                "cpu_workers: 1",
                "allow_unqualified: true",
                "",
            ]
        ),
        encoding="utf-8",
    )

    p_val = _cli(CLI_FACTORY, "validate-config", "--config", str(custom_yaml), "--check-native-scene", "--json")
    assert p_val.returncode == 0, p_val.stdout + p_val.stderr
    d_val = json.loads(p_val.stdout)
    assert d_val["custom_camera_poses"] == expected_cams

    p_ins = _cli(CLI_FACTORY, "inspect", "--config", str(custom_yaml), "--json")
    assert p_ins.returncode == 0, p_ins.stdout + p_ins.stderr
    d_ins = json.loads(p_ins.stdout)
    assert d_ins["custom_camera_poses"] == expected_cams
    assert d_ins["gate"]["live_gpu_qualified"] is False
    assert any("Custom camera pose" in r for r in d_ins["gate"]["unqualified_reasons"])

    bundle_dir = tmp_path / "custom_cam_bundle"
    p_plan = _cli(CLI_FACTORY, "plan", "--config", str(custom_yaml), "--out-dir", str(bundle_dir), "--json")
    assert p_plan.returncode == 0, p_plan.stdout + p_plan.stderr
    d_plan = json.loads(p_plan.stdout)
    assert d_plan["job_spec"]["custom_camera_poses"] == expected_cams
    assert d_plan["custom_camera_poses"] == expected_cams

    p_br = _cli(CLI_FACTORY, "stage1-bridge", "--bundle-dir", str(bundle_dir), "--task", "cube_stack_v1", "--json")
    assert p_br.returncode == 0, p_br.stdout + p_br.stderr
    d_br = json.loads(p_br.stdout)
    assert d_br["custom_camera_poses"] == expected_cams
    assert d_br["canonical_qualified"] is False
    assert "--custom-camera-pose" in d_br["next_guarded_stage1_command"]
    assert "--allow-unqualified-task" in d_br["next_guarded_stage1_command"]

    p_ts = _cli(
        CLI_TWO_STAGE,
        "--mode",
        "plan_only",
        "--task",
        "cube_stack_v1",
        "--plan-bundle-dir",
        str(bundle_dir),
    )
    assert p_ts.returncode == 0, p_ts.stdout + p_ts.stderr
    d_ts = json.loads(p_ts.stdout)
    assert d_ts["custom_camera_poses"] == expected_cams
    nsv = d_ts["native_scene_validated"]
    assert nsv["custom_camera_poses"] == expected_cams
    assert nsv["overview_pos_m"] == [0.05, 0.0, 0.65]
    assert nsv["overview_focal_length_mm"] == 27.0

    # All five stages MUST agree on the exact same effective_scene_digest!
    digests = {
        "validate-config": d_val["effective_scene_digest"],
        "inspect": d_ins["effective_scene_digest"],
        "plan": d_plan["effective_scene_digest"],
        "stage1-bridge": d_br["effective_scene_digest"],
        "run_two_stage_factory": d_ts["effective_scene_digest"],
    }
    assert len(set(digests.values())) == 1, digests

    # Negative 1: runner rejects mismatched --custom-camera-pose vs bundle JobSpec.
    p_ts_bad = _cli(
        CLI_TWO_STAGE,
        "--mode",
        "plan_only",
        "--task",
        "cube_stack_v1",
        "--plan-bundle-dir",
        str(bundle_dir),
        "--custom-camera-pose",
        'overview={"pos_m":[0.1,0,0.65],"focal_length_mm":27}',
    )
    assert p_ts_bad.returncode != 0 and "custom_camera_poses mismatch" in p_ts_bad.stderr

    # Negative 2: canonical cube_handover_v1 + custom_camera_poses WITHOUT --allow-unqualified -> HOLD.
    p_hold = _cli(
        CLI_FACTORY,
        "inspect",
        "--task",
        "cube_handover_v1",
        "--profile",
        "canonical_n16_32g",
        "--custom-camera-pose",
        'overview={"pos_m":[0.05,0,0.65],"focal_length_mm":27}',
        "--json",
    )
    assert p_hold.returncode == 4
    d_hold = json.loads(p_hold.stdout)
    assert d_hold["gate"]["status"] == "HOLD"
    assert d_hold["gate"]["live_gpu_qualified"] is False
    assert any("Custom camera pose" in r for r in d_hold["gate"]["unqualified_reasons"])

    # Negative 3: init-config writes canonical custom_camera_poses and roundtrips cleanly.
    init_cam = tmp_path / "init_custom_cam.yaml"
    p_init = _cli(
        CLI_FACTORY,
        "init-config",
        "--task",
        "cube_stack_v1",
        "--custom-camera-pose",
        'overview={"pos_m":[0.05,0,0.65],"focal_length_mm":27}',
        "--seed-base",
        "1007705",
        "--allow-unqualified",
        "--out",
        str(init_cam),
        "--json",
    )
    assert p_init.returncode == 0, p_init.stdout + p_init.stderr
    assert json.loads(p_init.stdout)["config"]["custom_camera_poses"] == expected_cams

    # Negative 4: direct pre-torch Stage 2 rejects mismatched custom_camera_poses vs Stage 1 JobSpec.
    fx_dir = tmp_path / "sort_cam_s1"
    fx = _build_synthetic_multi_object_fixture(fx_dir, task_id="bimanual_cube_sort_v1", seed=1007710)
    fake_usd = tmp_path / "fake_cam.usd"
    fake_usd.write_bytes(b"synthetic-usd-cam-test")
    rec_p = fx["receipt_p"]
    rec_doc = json.loads(rec_p.read_text(encoding="utf-8"))
    emb_c = canonical_so101_embodiment()
    js_no_cam = build_factory_job_spec(
        task_id="bimanual_cube_sort_v1",
        generator_id="bimanual_ik_spline_v1",
        category="nominal",
        seeds=[1007710],
        profile_id="canonical_n1",
        physics_backend="ov_physx",
        renderer_variant="ovrtx_pathtraced",
        resolution_hw=(480, 480),
        template_scene_digest=get_task_spec("bimanual_cube_sort_v1").scene_spec.spec_digest(),
        embodiment_digest=emb_c.spec_digest(),
    )
    rec_doc["provenance"]["robot_usd_sha256"] = _sha256_file(fake_usd)
    rec_doc["provenance"]["profile_id"] = "canonical_n1"
    rec_doc["provenance"]["job_spec"] = js_no_cam
    rec_doc["provenance"]["job_spec_digest"] = js_no_cam["job_spec_digest"]
    rec_p.write_text(json.dumps(rec_doc, indent=2) + "\n", encoding="utf-8")
    owner_p = _sign_synthetic_owner(
        rec_p,
        fx_dir,
        fake_usd,
        job_identity_digest=rec_doc["provenance"].get("job_identity_digest"),
        run_request_digest=rec_doc["provenance"].get("run_request_digest"),
        task_id="bimanual_cube_sort_v1",
        profile_id="canonical_n1",
    )
    monkeypatch.setattr(bf_mod, "check_stage1_dual_evidence", lambda *a, **kw: {"synthetic_stub": True})
    with pytest.raises(ValueError, match="custom_camera_poses"):
        run_stage2_task_batched_render_and_export(
            rec_doc["certified_records"],
            task_id="bimanual_cube_sort_v1",
            out_dir=tmp_path / "s2_bad_cam",
            robot_usd_path=fake_usd,
            stage1_receipt_path=rec_p,
            owner_receipt_path=owner_p,
            custom_camera_poses=expected_cams,
            expected_job_spec_digest=js_no_cam["job_spec_digest"],
            allow_noncanonical_robot_usd=True,
        )

    # Negative 5: tampered plan_job_manifest.json custom_camera_poses rejected by load_and_verify_plan_bundles.
    tamp = tmp_path / "tamper_cam_bundle"
    tamp.mkdir()
    for fp in bundle_dir.iterdir():
        (tamp / fp.name).write_bytes(fp.read_bytes())
    mp = tamp / "plan_job_manifest.json"
    mdoc = json.loads(mp.read_text(encoding="utf-8"))
    mdoc["job_spec"]["custom_camera_poses"] = {}
    mp.write_text(json.dumps(mdoc, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_and_verify_plan_bundles(tamp, expected_task_id="cube_stack_v1")


@pytest.mark.sim_deps
def test_p1_profile_env_count_early_rejection_and_custom_gpu_candidate_cpu(tmp_path: Path) -> None:
    # Exact audit repro: init-config rejects canonical_n1 with N=2/2 early (no file written).
    bad_n2 = tmp_path / "bad_canon_n2.yaml"
    p_bad = _cli(
        CLI_FACTORY,
        "init-config",
        "--task",
        "cube_stack_v1",
        "--profile",
        "canonical_n1",
        "--num-cert-envs",
        "2",
        "--num-render-envs",
        "2",
        "--allow-unqualified",
        "--out",
        str(bad_n2),
        "--json",
    )
    assert p_bad.returncode == 4
    d_bad = json.loads(p_bad.stdout)
    assert d_bad["status"] == "HOLD"
    assert any("canonical_n1" in b and "num_cert_envs=1" in b for b in d_bad["gate"]["hard_blockers"])
    assert not bad_n2.exists()

    # Hand-authored YAML with canonical_n1 N=2/2 rejected by BOTH validate-config and plan.
    bad_yaml = tmp_path / "hand_canon_n2.yaml"
    bad_yaml.write_text(
        "schema_version: so101_factory_config_v1\ntask_id: cube_stack_v1\nprofile_id: canonical_n1\n"
        "physics_backend: ov_physx\nrenderer_variant: ovrtx_pathtraced\nnum_cert_envs: 2\nnum_render_envs: 2\n"
        "seed_base: 1007720\nallow_unqualified: true\n",
        encoding="utf-8",
    )
    assert _cli(CLI_FACTORY, "validate-config", "--config", str(bad_yaml), "--json").returncode == 4
    assert _cli(CLI_FACTORY, "plan", "--config", str(bad_yaml), "--json").returncode == 4

    # Positive custom hardware candidate: custom_gpu_candidate N=2/2 passes with live_gpu_qualified=False.
    cust_yaml = tmp_path / "custom_n2.yaml"
    p_ok = _cli(
        CLI_FACTORY,
        "init-config",
        "--task",
        "cube_stack_v1",
        "--profile",
        "custom_gpu_candidate",
        "--num-cert-envs",
        "2",
        "--num-render-envs",
        "2",
        "--seed-base",
        "1007720",
        "--allow-unqualified",
        "--out",
        str(cust_yaml),
        "--json",
    )
    assert p_ok.returncode == 0, p_ok.stdout + p_ok.stderr
    assert json.loads(p_ok.stdout)["gate"]["live_gpu_qualified"] is False
    assert _cli(CLI_FACTORY, "validate-config", "--config", str(cust_yaml), "--check-native-scene", "--json").returncode == 0

    cust_bundle = tmp_path / "custom_n2_bundle"
    p_cplan = _cli(CLI_FACTORY, "plan", "--config", str(cust_yaml), "--out-dir", str(cust_bundle), "--json")
    assert p_cplan.returncode == 0, p_cplan.stdout + p_cplan.stderr
    p_cbr = _cli(CLI_FACTORY, "stage1-bridge", "--bundle-dir", str(cust_bundle), "--task", "cube_stack_v1", "--json")
    assert p_cbr.returncode == 0, p_cbr.stdout + p_cbr.stderr
    d_cbr = json.loads(p_cbr.stdout)
    assert d_cbr["effective_profile_id"] == "custom_gpu_candidate"
    assert "--num-cert-envs 2 --num-render-envs 2" in d_cbr["next_guarded_stage1_command"]
    assert "--allow-unqualified-task" in d_cbr["next_guarded_stage1_command"]

    p_cts = _cli(CLI_TWO_STAGE, "--mode", "plan_only", "--task", "cube_stack_v1", "--plan-bundle-dir", str(cust_bundle))
    assert p_cts.returncode == 0, p_cts.stdout + p_cts.stderr
    d_cts = json.loads(p_cts.stdout)
    assert d_cts["num_cert_envs"] == 2 and d_cts["num_render_envs"] == 2
    assert d_cts["profile_id"] == "custom_gpu_candidate"

    # Negative: custom_gpu_candidate without --allow-unqualified -> HOLD; N=32 -> HOLD; forced canonical_n1 bridge -> REFUSED.
    assert _cli(CLI_FACTORY, "init-config", "--task", "cube_stack_v1", "--profile", "custom_gpu_candidate", "--num-cert-envs", "2", "--num-render-envs", "2").returncode == 4
    assert _cli(CLI_FACTORY, "init-config", "--task", "cube_stack_v1", "--profile", "custom_gpu_candidate", "--num-cert-envs", "32", "--allow-unqualified").returncode == 4
    p_br_bad = _cli(CLI_FACTORY, "stage1-bridge", "--bundle-dir", str(cust_bundle), "--profile", "canonical_n1", "--json")
    assert p_br_bad.returncode == 4
    assert json.loads(p_br_bad.stdout)["status"] == "BRIDGE_REFUSED"
