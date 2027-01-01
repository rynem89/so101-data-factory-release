"""CPU tests for full-spectrum hardware profiles (entry-level through datacenter/multi-GPU), selector, and seed sharding."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bimanual_so101.factory import (
    VALID_PROFILE_PREFERENCES,
    build_gpu_followup_matrix,
    canonical_so101_embodiment,
    evaluate_factory_config,
    get_hardware_profile,
    get_task_spec,
    load_factory_config,
    load_hardware_profiles,
    plan_multi_gpu_seed_shards,
    resolve_render_config,
    select_hardware_profile,
    validate_factory_combination,
)

from bimanual_so101.core.paths import build_safe_subprocess_env

_ENV = build_safe_subprocess_env(
    {
        "PYTHONPATH": str(SRC_DIR),
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
    }
)


def test_all_16_profiles_and_sole_qualified() -> None:
    profs = load_hardware_profiles()
    assert len(profs) == 17
    assert "laptop_8gb" in profs and profs["laptop_8gb"].qualification.status == "unqualified"
    qualified = [pid for pid, p in profs.items() if p.qualification.status == "gpu_qualified"]
    assert qualified == ["canonical_n16_32g"]

    high_end_new = {
        "rtx5090_32g_high_throughput_candidate",
        "rtx5090_32g_high_fidelity_720_candidate",
        "pro_48g_high_throughput_candidate",
        "datacenter_80g_high_throughput_candidate",
        "datacenter_80g_high_fidelity_1024_candidate",
        "multi_gpu_sharded_candidate",
        "adaptive_high_end_custom_candidate",
    }
    assert high_end_new <= set(profs.keys())
    for pid in high_end_new:
        p = profs[pid]
        assert p.qualification.status == "unqualified"
        assert p.qualification.gpu_physics_qualified is False
        assert p.qualification.gpu_render_qualified is False
        assert p.default_physics_backend == "ov_physx"
        assert p.default_renderer_variant == "ovrtx_pathtraced"
        d = p.to_dict()
        assert {"tier", "render_fidelity_tier", "gpu_count", "max_custom_envs"} <= set(d.keys())

    assert profs["custom_gpu_candidate"].max_custom_envs == 16
    assert profs["adaptive_high_end_custom_candidate"].max_custom_envs == 256
    assert profs["multi_gpu_sharded_candidate"].gpu_count == 2


def test_select_hardware_profile_auto_and_manual_no_downgrade() -> None:
    assert "max_fidelity" in VALID_PROFILE_PREFERENCES

    # Zero GPUs -> cpu_dev_only
    s_cpu = select_hardware_profile(profile_id="auto", host_hardware={"gpus": []})
    assert s_cpu["selected_profile_id"] == "cpu_dev_only"
    assert s_cpu["forced_downgrade"] is False

    # 8G / 12G / 16G / 24G workstation / 24G L4
    assert select_hardware_profile(target_gpu_vram_gib=8)["selected_profile_id"] == "budget_8g_256_candidate"
    assert select_hardware_profile(target_gpu_vram_gib=12)["selected_profile_id"] == "entry_12g_candidate"
    assert select_hardware_profile(target_gpu_vram_gib=16)["selected_profile_id"] == "midrange_16g_candidate"
    assert select_hardware_profile(target_gpu_vram_gib=24, target_gpu_name="RTX 4090")["selected_profile_id"] == "workstation_24g_candidate"
    assert select_hardware_profile(target_gpu_vram_gib=24, target_gpu_name="NVIDIA L4")["selected_profile_id"] == "cloud_l4_24g_candidate"
    # L40S is 48G Pro, NOT L4!
    assert select_hardware_profile(target_gpu_vram_gib=48, target_gpu_name="NVIDIA L40S")["selected_profile_id"] == "pro_48g_high_throughput_candidate"

    # RTX 5090 32G across all 4 preferences
    assert select_hardware_profile(target_gpu_vram_gib=32, preference="balanced")["selected_profile_id"] == "canonical_n16_32g"
    assert select_hardware_profile(target_gpu_vram_gib=32, preference="max_throughput")["selected_profile_id"] == "rtx5090_32g_high_throughput_candidate"
    assert select_hardware_profile(target_gpu_vram_gib=32, preference="max_fidelity")["selected_profile_id"] == "rtx5090_32g_high_fidelity_720_candidate"
    assert select_hardware_profile(target_gpu_vram_gib=32, preference="canonical_qualified_only")["selected_profile_id"] == "canonical_n16_32g"

    # 48G Pro NEVER clamped to 32G!
    s_48_fid = select_hardware_profile(target_gpu_vram_gib=48, preference="max_fidelity")
    assert s_48_fid["selected_profile_id"] == "pro_48g_high_throughput_candidate"
    assert s_48_fid["profile"]["max_total_vram_mib"] == 43008
    assert s_48_fid["recommended_resolution_override"] == [720, 720]
    assert s_48_fid["forced_downgrade"] is False

    # 80G Datacenter balanced/max_throughput vs max_fidelity 1024x1024
    s_80_thr = select_hardware_profile(target_gpu_vram_gib=80, preference="max_throughput")
    assert s_80_thr["selected_profile_id"] == "datacenter_80g_high_throughput_candidate"
    assert s_80_thr["profile"]["max_total_vram_mib"] == 73728
    s_80_fid = select_hardware_profile(target_gpu_vram_gib=80, preference="max_fidelity")
    assert s_80_fid["selected_profile_id"] == "datacenter_80g_high_fidelity_1024_candidate"
    assert s_80_fid["profile"]["default_resolution_hw"] == [1024, 1024]

    # 2x80G multi-GPU & heterogeneous multi-GPU (uses min VRAM safely!)
    s_2x80 = select_hardware_profile(target_gpu_vram_gib=80, target_gpu_count=2)
    assert s_2x80["selected_profile_id"] == "multi_gpu_sharded_candidate"
    assert s_2x80["effective_gpu_count"] == 2
    s_het = select_hardware_profile(
        profile_id="auto",
        host_hardware={
            "gpus": [
                {"name": "H100 80GB", "memory_total_mib": 81920.0, "driver_version": "570.1"},
                {"name": "L4 24GB", "memory_total_mib": 24576.0, "driver_version": "570.1"},
            ]
        },
    )
    assert s_het["selected_profile_id"] == "multi_gpu_sharded_candidate"
    assert s_het["effective_gpu_vram_gib"] == pytest.approx(24.0)
    assert s_het["effective_gpu_count"] == 2

    # Manual override preserves chosen profile with zero forced downgrade even on 0-GPU host.
    s_man = select_hardware_profile(
        profile_id="datacenter_80g_high_fidelity_1024_candidate",
        host_hardware={"gpus": []},
    )
    assert s_man["selection_mode"] == "manual"
    assert s_man["selected_profile_id"] == "datacenter_80g_high_fidelity_1024_candidate"
    assert s_man["forced_downgrade"] is False


@pytest.mark.sim_deps
def test_adaptive_high_end_custom_candidate_and_example_yamls(tmp_path: Path) -> None:
    task = get_task_spec("cube_stack_v1")
    emb = canonical_so101_embodiment()
    hi_prof = get_hardware_profile("adaptive_high_end_custom_candidate")
    rc = resolve_render_config(hi_prof)
    for n_cert, n_ren in ((64, 32), (128, 64)):
        g = validate_factory_combination(
            task, emb, hi_prof, "ov_physx", rc, num_cert_envs=n_cert, num_render_envs=n_ren, allow_unqualified=True
        )
        assert g["status"] == "cpu_plan_candidate_only"
        assert g["live_gpu_qualified"] is False
    # Over max_custom_envs=256 MUST fail closed
    g_bad = validate_factory_combination(
        task, emb, hi_prof, "ov_physx", rc, num_cert_envs=257, num_render_envs=16, allow_unqualified=True
    )
    assert g_bad["status"] == "HOLD" and "256" in " ".join(g_bad["hard_blockers"])

    # Original custom_gpu_candidate still caps at 16
    orig_custom = get_hardware_profile("custom_gpu_candidate")
    g_orig_bad = validate_factory_combination(
        task, emb, orig_custom, "ov_physx", resolve_render_config(orig_custom), num_cert_envs=32, num_render_envs=16, allow_unqualified=True
    )
    assert g_orig_bad["status"] == "HOLD" and "[1, 16]" in " ".join(g_orig_bad["hard_blockers"])

    # Both new high-end example YAMLs pass validate-config --check-native-scene
    for rel in (
        "configs/factory/examples/cooperative_stack_bimanual_n1_hold.yaml",
        "configs/factory/examples/multicolor_cube_sort_n1_hold.yaml",
    ):
        cfg = load_factory_config(REPO_ROOT / rel)
        rep = evaluate_factory_config(cfg, allow_unqualified_override=True, check_native_scene=False)
        assert rep["ok"] is True
        assert rep["gate"]["live_gpu_qualified"] is False
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "so101_factory.py"),
                "validate-config",
                "--config",
                str(REPO_ROOT / rel),
                "--check-native-scene",
                "--json",
            ],
            capture_output=True,
            text=True,
            env=_ENV,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        doc = json.loads(proc.stdout)
        assert doc["ok"] is True
        assert doc["native_scene_check"]["ok"] is True

    # End-to-end init-config -> plan -> stage1-bridge with adaptive_high_end_custom_candidate N=64/32
    cfg_p = tmp_path / "hi_custom.yaml"
    plan_dir = tmp_path / "hi_plan"
    p_init = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "so101_factory.py"),
            "init-config",
            "--task",
            "cube_stack_v1",
            "--profile",
            "adaptive_high_end_custom_candidate",
            "--num-cert-envs",
            "64",
            "--num-render-envs",
            "32",
            "--seed-base",
            "985500",
            "--allow-unqualified",
            "--out",
            str(cfg_p),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p_init.returncode == 0, p_init.stderr + p_init.stdout
    p_plan = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "so101_factory.py"),
            "plan",
            "--config",
            str(cfg_p),
            "--out-dir",
            str(plan_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p_plan.returncode == 0, p_plan.stderr + p_plan.stdout
    p_br = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "so101_factory.py"),
            "stage1-bridge",
            "--bundle-dir",
            str(plan_dir),
            "--task",
            "cube_stack_v1",
            "--profile",
            "adaptive_high_end_custom_candidate",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p_br.returncode == 0, p_br.stderr + p_br.stdout
    br_doc = json.loads(p_br.stdout)
    assert br_doc["effective_profile_id"] == "adaptive_high_end_custom_candidate"
    assert br_doc["job_spec"]["num_cert_envs"] == 64
    assert br_doc["job_spec"]["num_render_envs"] == 32


def test_multi_gpu_seed_shards_disjoint_and_pool_guarded() -> None:
    for n_gpus in (2, 4):
        plan = plan_multi_gpu_seed_shards(seed_base=990000, total_episodes=101, gpu_count=n_gpus)
        assert plan["disjoint_verified"] is True
        assert plan["requires_independent_receipts"] is True
        assert plan["cross_gpu_physx_claimed"] is False
        assert len(plan["shards"]) == n_gpus
        seen: list[int] = []
        for idx, sh in enumerate(plan["shards"]):
            assert sh["gpu_index"] == idx
            assert sh["cuda_visible_devices"] == str(idx)
            seen.extend(range(sh["seed_range"][0], sh["seed_range"][1] + 1))
        assert seen == list(range(990000, 990101))

    # Reserved eval/holdout/clean100 seeds MUST fail closed
    for bad_base in (5000, 9000, 940000):
        with pytest.raises(ValueError, match="conflict"):
            plan_multi_gpu_seed_shards(seed_base=bad_base, total_episodes=4, gpu_count=2)
    with pytest.raises(ValueError, match="total_episodes"):
        plan_multi_gpu_seed_shards(seed_base=990000, total_episodes=2, gpu_count=4)
    with pytest.raises(ValueError, match="gpu_count"):
        plan_multi_gpu_seed_shards(seed_base=990000, total_episodes=4, gpu_count=0)


def test_gpu_followup_matrix_full_spectrum_and_clis() -> None:
    # 80G+ scales up to N=128/64 and lists all 4 render fidelity tiers
    mat_80 = build_gpu_followup_matrix(
        profile_id="auto",
        target_gpu_vram_gib=80.0,
        target_gpu_count=2,
        preference="max_throughput",
    )
    assert mat_80["execution_domain"] == "gpu_plan_only_unmeasured"
    assert mat_80["live_authorized"] is False
    assert mat_80["fabricated_speed_claims"] is False
    assert mat_80["forced_downgrade"] is False
    assert mat_80["target_profile"]["profile_id"] == "multi_gpu_sharded_candidate"
    assert mat_80["multi_gpu_sharding_plan"]["gpu_count"] == 2
    s1 = next(l for l in mat_80["lanes"] if l["lane_id"] == "stage1_physics_cert")
    s2 = next(l for l in mat_80["lanes"] if l["lane_id"] == "stage2_render_encode_export")
    assert 128 in s1["knob_ladder"]["num_cert_envs"]
    assert 64 in s2["knob_ladder"]["num_render_envs"]
    res_list = [rp["resolution_hw"] for rp in s2["render_profiles"]]
    assert [256, 256] in res_list and [480, 480] in res_list and [720, 720] in res_list and [1024, 1024] in res_list

    # CLI checks: so101_factory.py select-profile, autotune_ceilings.py select-profile, gpu-matrix --profile auto
    p1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "so101_factory.py"), "select-profile", "--target-gpu-vram-gib", "80", "--preference", "max_fidelity", "--json"],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr + p1.stdout
    assert json.loads(p1.stdout)["selected_profile_id"] == "datacenter_80g_high_fidelity_1024_candidate"

    p2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "autotune_ceilings.py"), "select-profile", "--target-gpu-vram-gib", "48", "--preference", "max_throughput", "--json"],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr + p2.stdout
    assert json.loads(p2.stdout)["selected_profile_id"] == "pro_48g_high_throughput_candidate"

    p3 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "autotune_ceilings.py"),
            "gpu-matrix",
            "--profile",
            "auto",
            "--target-gpu-vram-gib",
            "80",
            "--target-gpu-count",
            "2",
            "--preference",
            "max_throughput",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p3.returncode == 0, p3.stderr + p3.stdout
    gm = json.loads(p3.stdout)
    assert gm["target_profile"]["profile_id"] == "multi_gpu_sharded_candidate"
    assert gm["multi_gpu_sharding_plan"]["disjoint_verified"] is True

    # Zero top-level heavy imports in modified modules/scripts
    forbidden = {"torch", "isaaclab", "warp", "cuda", "pynvml"}
    for rel in (
        "src/bimanual_so101/factory/contracts.py",
        "src/bimanual_so101/factory/profiles.py",
        "src/bimanual_so101/factory/config_loader.py",
        "src/bimanual_so101/factory/adaptive_ceiling.py",
        "scripts/so101_factory.py",
        "scripts/autotune_ceilings.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{rel}: top-level import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{rel}: top-level from {node.module}"


def test_audit_regression_probes_caps_gates_and_inputs(tmp_path: Path) -> None:
    # 1. Invalid inputs rejected by select_hardware_profile()
    for bad_vram in (-1, 0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            select_hardware_profile(target_gpu_vram_gib=bad_vram)
    for bad_cnt in (0, -2, True, 1.5):
        with pytest.raises(ValueError):
            select_hardware_profile(target_gpu_vram_gib=32, target_gpu_count=bad_cnt)
    with pytest.raises(ValueError):
        select_hardware_profile(profile_id="auto", host_hardware={"gpus": {}})

    # 2. Heterogeneous < 24 GiB multi-GPU notes skipped extra GPU in rationale
    s_12_80 = select_hardware_profile(
        profile_id="auto",
        host_hardware={
            "gpus": [
                {"name": "RTX 3060 12GB", "memory_total_mib": 12288.0, "driver_version": "570.1"},
                {"name": "H100 80GB", "memory_total_mib": 81920.0, "driver_version": "570.1"},
            ]
        },
    )
    assert s_12_80["selected_profile_id"] == "entry_12g_candidate"
    assert "below the 24 GiB" in s_12_80["rationale"]

    # 3. Multi-GPU 2x24G and heterogeneous 80G+24G MUST clamp per-GPU cap to 21,504 MiB (NOT 73,728 MiB!)
    mat_2x24 = build_gpu_followup_matrix(profile_id="auto", target_gpu_vram_gib=24.0, target_gpu_count=2)
    assert mat_2x24["target_profile"]["profile_id"] == "multi_gpu_sharded_candidate"
    assert mat_2x24["recommended_cap_vram_mib"] == pytest.approx(21504.0)
    assert "CUDA_VISIBLE_DEVICES=<GPU_IDX>" in mat_2x24["lanes"][0]["guarded_cli_template"]
    assert "[--allow-unqualified-task]" in mat_2x24["lanes"][1]["guarded_cli_template"]
    assert "[--ffmpeg-threads <T>]" in mat_2x24["lanes"][1]["guarded_cli_template"]

    mat_het = build_gpu_followup_matrix(
        profile_id="auto",
        host_hw={
            "gpus": [
                {"name": "H100 80GB", "memory_total_mib": 81920.0, "driver_version": "570.1"},
                {"name": "L4 24GB", "memory_total_mib": 24576.0, "driver_version": "570.1"},
            ]
        },
    )
    assert mat_het["recommended_cap_vram_mib"] == pytest.approx(21504.0)

    # 4. Explicit target_gpu_vram_gib=80 overrides a smaller host GPU when profile_id='auto'
    mat_ovr = build_gpu_followup_matrix(
        profile_id="auto",
        host_hw={"gpus": [{"name": "L4 24GB", "memory_total_mib": 24576.0, "driver_version": "570.1"}]},
        target_gpu_vram_gib=80.0,
        preference="max_fidelity",
    )
    assert mat_ovr["target_profile"]["profile_id"] == "datacenter_80g_high_fidelity_1024_candidate"
    assert mat_ovr["default_resolution_hw"] == [1024, 1024]

    # 5. 48G max_fidelity preserves [720, 720] resolution override in matrix
    mat_48 = build_gpu_followup_matrix(profile_id="auto", target_gpu_vram_gib=48.0, preference="max_fidelity")
    assert mat_48["target_profile"]["profile_id"] == "pro_48g_high_throughput_candidate"
    assert mat_48["default_resolution_hw"] == [720, 720]

    # 6. No-GPU host + gpu-matrix --profile auto (no target-gpu-vram-gib) selects cpu_dev_only
    p_nogpu = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "autotune_ceilings.py"), "gpu-matrix", "--profile", "auto", "--json"],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p_nogpu.returncode == 0, p_nogpu.stderr + p_nogpu.stdout
    assert json.loads(p_nogpu.stdout)["target_profile"]["profile_id"] == "cpu_dev_only"

    # 7. Non-bundle cube_handover_v1 high-end N=32/16 or 1024x1024 MUST fail closed without --allow-unqualified-task
    for extra_args in (
        ["--num-cert-envs", "32", "--num-render-envs", "16"],
        ["--num-cert-envs", "16", "--num-render-envs", "16", "--resolution", "1024x1024"],
    ):
        p_live_blk = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_two_stage_factory.py"),
                "--mode",
                "stage1_only",
                "--task",
                "cube_handover_v1",
                *extra_args,
                "--out-dir",
                str(tmp_path / "should_not_exist"),
                "--execute",
                "--explicit-go",
            ],
            capture_output=True,
            text=True,
            env=_ENV,
            check=False,
        )
        assert p_live_blk.returncode != 0
        assert "--allow-unqualified-task" in (p_live_blk.stdout + p_live_blk.stderr)
        assert not (tmp_path / "should_not_exist").exists()

    # 8. Fixed unqualified profile stage1-bridge emits --allow-unqualified-task
    ht_cfg = tmp_path / "cube_stack_rtx5090_high_throughput_candidate.yaml"
    p_init = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "so101_factory.py"),
            "init-config",
            "--task",
            "cube_stack_v1",
            "--profile",
            "rtx5090_32g_high_throughput_candidate",
            "--count",
            "1",
            "--allow-unqualified",
            "--out",
            str(ht_cfg),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p_init.returncode == 0, p_init.stderr + p_init.stdout
    plan_dir = tmp_path / "ht_plan"
    p_pl = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "so101_factory.py"),
            "plan",
            "--config",
            str(ht_cfg),
            "--count",
            "1",
            "--out-dir",
            str(plan_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p_pl.returncode == 0, p_pl.stderr + p_pl.stdout
    p_br = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "so101_factory.py"),
            "stage1-bridge",
            "--bundle-dir",
            str(plan_dir),
            "--task",
            "cube_stack_v1",
            "--profile",
            "rtx5090_32g_high_throughput_candidate",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=_ENV,
        check=False,
    )
    assert p_br.returncode == 0, p_br.stderr + p_br.stdout
    assert "--allow-unqualified-task" in json.loads(p_br.stdout)["next_guarded_stage1_command"]
