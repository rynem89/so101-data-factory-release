"""CPU-only verification for the Dec 30 public release-maturity candidate."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bimanual_so101.factory.contracts import check_seed_pool_conflicts
from bimanual_so101.factory.tasks.multicolor_cube_sort import (
    MULTICOLOR_SORT_TASK_ID,
    SAME_COLOR_CONTRACT,
    TARGET_CUBE_COLORS_RGB,
    format_multicolor_sort_prompt,
    same_color_bin_rgb,
)
from bimanual_so101.policies.act_recipe import (
    ACTAdaptive1792kRecipe,
    compute_adaptive_step_count,
    compute_draw_indexed_wsd_lr,
    load_act_adaptive_config,
)
from bimanual_so101.sim.scene_multicolor_sort import validate_multicolor_sort_stage1_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )
    return env


def test_act_adaptive_1792k_recipe_and_config_parity() -> None:
    cfg = load_act_adaptive_config()
    rec = ACTAdaptive1792kRecipe()
    assert cfg["recipe_id"] == rec.recipe_id == "act_adaptive_v2_d1792000_clean100"
    assert cfg["training"]["target_draws"] == 1_792_000
    assert cfg["training"]["effective_batch_size"] == 96
    steps, partial = compute_adaptive_step_count(1_792_000, 96)
    assert (steps, partial) == (18_667, 64)
    assert cfg["training"]["optimizer_steps"] == steps
    assert cfg["training"]["partial_final_step_draws"] == partial

    # Draw-indexed WSD check
    wsd = cfg["training"]["wsd_draws_schedule"]
    peak = float(cfg["training"]["lr_main_peak"])
    lr0 = compute_draw_indexed_wsd_lr(
        0,
        peak_lr=peak,
        warmup_draws=wsd["warmup_draws"],
        stable_draws=wsd["stable_draws"],
        decay_draws=wsd["decay_draws"],
        min_lr_ratio=wsd["min_lr_ratio"],
    )
    lr_mid = compute_draw_indexed_wsd_lr(
        wsd["warmup_draws"] + 100_000,
        peak_lr=peak,
        warmup_draws=wsd["warmup_draws"],
        stable_draws=wsd["stable_draws"],
        decay_draws=wsd["decay_draws"],
        min_lr_ratio=wsd["min_lr_ratio"],
    )
    lr_end = compute_draw_indexed_wsd_lr(
        wsd["total_wsd_draws"],
        peak_lr=peak,
        warmup_draws=wsd["warmup_draws"],
        stable_draws=wsd["stable_draws"],
        decay_draws=wsd["decay_draws"],
        min_lr_ratio=wsd["min_lr_ratio"],
    )
    assert lr0 == pytest.approx(peak * wsd["min_lr_ratio"])
    assert lr_mid == pytest.approx(peak)
    assert lr_end == pytest.approx(peak * wsd["min_lr_ratio"])
    lr_wu_mid = compute_draw_indexed_wsd_lr(
        wsd["warmup_draws"] // 2,
        peak_lr=peak,
        warmup_draws=wsd["warmup_draws"],
        stable_draws=wsd["stable_draws"],
        decay_draws=wsd["decay_draws"],
        min_lr_ratio=wsd["min_lr_ratio"],
    )
    lr_1792k = compute_draw_indexed_wsd_lr(
        1_792_000,
        peak_lr=peak,
        warmup_draws=wsd["warmup_draws"],
        stable_draws=wsd["stable_draws"],
        decay_draws=wsd["decay_draws"],
        min_lr_ratio=wsd["min_lr_ratio"],
    )
    assert lr_wu_mid == pytest.approx(0.55 * peak)
    assert lr_1792k == pytest.approx(0.55 * peak)
    assert cfg["measured_reference_evidence"]["locked40_rw_retreat"] == "20/40"
    assert cfg["measured_reference_evidence"]["locked40_strict1050"] == "18/40"
    assert cfg["measured_reference_evidence"]["simulation_only"] is True


def test_train_act_adaptive_dry_run_and_cpu_proof() -> None:
    p_dry = subprocess.run(
        [
            sys.executable,
            "scripts/train_act.py",
            "--recipe",
            "adaptive_1792k",
            "--phys-batch",
            "24",
            "--eff-batch",
            "96",
            "--target-draws",
            "1792000",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_dry.returncode == 0, p_dry.stderr + p_dry.stdout
    dry_payload = json.loads(p_dry.stdout)
    assert dry_payload["portable_worker_integrated"] is True
    assert dry_payload["final_micro_sizes"] == [24, 24, 16]
    assert dry_payload["adaptive_hyperparams"]["total_updates"] == 18_667
    assert dry_payload["gpu_touched"] is False

    # Refuse --execute without --explicit-go
    p_refuse = subprocess.run(
        [sys.executable, "scripts/train_act.py", "--recipe", "adaptive_1792k", "--execute"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_refuse.returncode != 0

    p_wsd = subprocess.run(
        [sys.executable, "scripts/train_act.py", "--cpu-proof-adaptive-wsd"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_wsd.returncode == 0, p_wsd.stderr + p_wsd.stdout
    payload = json.loads(p_wsd.stdout)
    assert payload["ok"] is True
    assert payload["optimizer_steps"] == 18_667
    assert payload["final_micro_sizes"] == [24, 24, 16]
    assert payload["portable_worker_integrated"] is True


def test_capacity_matrix_evidence_integrity() -> None:
    path = REPO_ROOT / "docs/reference_evidence/act_adaptive_v2_capacity_matrix_measured.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["status"] == "pass"
    assert data["source_receipt_sha256"] == "be1202772f9b61037556918b81af97c0e500b4f04c2c9ff48cd6974d1228adc5"
    assert len(data["rows"]) == 14
    assert data["winner_row_id"] == "fast_b24_e96"
    assert data["winner"]["steady_draws_per_s"] == pytest.approx(302.9395, rel=1e-4)
    assert data["winner"]["peak_total_vram_mib"] == pytest.approx(12104.0)


def test_export_checkpoint_bundle_pass_and_rejects(tmp_path: Path) -> None:
    ckpt = tmp_path / "synth_ckpt"
    ckpt.mkdir()
    weights = ckpt / "model.safetensors"
    weights.write_bytes(b"synthetic-weights-not-real")
    (ckpt / "config.json").write_text(json.dumps({"policy_type": "act", "clean": True}), encoding="utf-8")
    actual_sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    out_ok = tmp_path / "export_ok.json"
    p_ok = subprocess.run(
        [
            sys.executable,
            "scripts/export_checkpoint_bundle.py",
            "--policy-type",
            "act",
            "--checkpoint-dir",
            str(ckpt),
            "--expected-weights-sha256",
            actual_sha,
            "--out-manifest",
            str(out_ok),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert p_ok.returncode == 0, p_ok.stderr
    manifest = json.loads(out_ok.read_text(encoding="utf-8"))
    assert manifest["weights_sha256"] == actual_sha
    assert manifest["uploaded"] is False
    assert manifest["gpu_touched"] is False

    # Wrong SHA rejected
    p_bad_sha = subprocess.run(
        [
            sys.executable,
            "scripts/export_checkpoint_bundle.py",
            "--policy-type",
            "diffusion",
            "--checkpoint-dir",
            str(ckpt),
            "--expected-weights-sha256",
            "0" * 64,
            "--out-manifest",
            str(tmp_path / "export_bad_sha.json"),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert p_bad_sha.returncode == 4

    # Private path leak rejected
    (ckpt / "config.json").write_text(json.dumps({"leaked": "/home/" + "alice/secret"}), encoding="utf-8")
    p_leak = subprocess.run(
        [
            sys.executable,
            "scripts/export_checkpoint_bundle.py",
            "--policy-type",
            "act",
            "--checkpoint-dir",
            str(ckpt),
            "--out-manifest",
            str(tmp_path / "export_leak.json"),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert p_leak.returncode == 4


def test_corrective_config_and_dry_run_and_fresh_seed_pools() -> None:
    cfg_rel = "configs/factory/examples/cube_handover_corrective_phases_hold.yaml"
    p_val = subprocess.run(
        [sys.executable, "scripts/so101_factory.py", "validate-config", "--config", cfg_rel, "--json"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_val.returncode == 4, p_val.stderr + p_val.stdout
    val_payload = json.loads(p_val.stdout)
    assert val_payload["status"] == "HOLD"
    assert val_payload["gate"]["hard_blockers"] == []
    assert val_payload["seed_check"]["ok"] is True
    assert val_payload["config"]["category"] == "cat2_pickup_corr"

    p_gen = subprocess.run(
        [
            sys.executable,
            "scripts/generate_schedulegen_demos.py",
            "--categories",
            "cat2_pickup_corr",
            "cat3_handover_corr",
            "cat4_dual_corr",
            "--seed-base",
            "971000",
            "--count-per-category",
            "1",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_gen.returncode == 0, p_gen.stderr + p_gen.stdout

    fresh_seeds = list(range(971000, 971100)) + list(range(972100, 972900)) + [990101]
    res = check_seed_pool_conflicts(fresh_seeds, purpose="fresh_generation")
    assert res["ok"] is True
    assert res["conflicts"] == []


def test_hf_cards_manifest_and_release_audit_cli() -> None:
    import re
    pm = json.loads((REPO_ROOT / "docs/hf_cards/PUBLISH_MANIFEST_TEMPLATE.json").read_text(encoding="utf-8"))
    assert pm["published"] is False
    assert pm["owner_upload_required"] is True
    assert pm["license_status"] == "OWNER_LICENSE_DECISION_REQUIRED"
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
    for rel_card in (
        "docs/hf_cards/DATASET_CARD_clean100.md",
        "docs/hf_cards/MODEL_CARD_diffusion_28k_ema.md",
        "docs/hf_cards/MODEL_CARD_act_adaptive_1792k_ema.md",
    ):
        txt = (REPO_ROOT / rel_card).read_text(encoding="utf-8")
        assert "-private-stage" not in txt
        for url in re.findall(r"https://huggingface\.co/[^\s)\]`>\"']+", txt):
            assert url.rstrip(".,;") in allowed_hf_urls, f"Unapproved HF URL in {rel_card}: {url}"

    p_ok = subprocess.run(
        [sys.executable, "scripts/audit_release_readiness.py", "--json"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_ok.returncode == 0, p_ok.stderr + p_ok.stdout
    rep = json.loads(p_ok.stdout)
    assert rep["hard_checks_ok"] is True
    assert rep["root_license_present"] is True
    assert hashlib.sha256((REPO_ROOT / "LICENSE").read_bytes()).hexdigest() == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    assert rep["source_hygiene_and_license_gate_ok"] is True
    assert rep["owner_publication_approved"] is False
    assert any("HOLD_OWNER_PUBLICATION_NOT_APPROVED" in x for x in rep["owner_hold_gates"])
    assert any("HOLD_EXTERNAL_REDISTRIBUTION_RIGHTS" in x for x in rep["owner_hold_gates"])
    assert not any("HOLD_LEGACY" in x for x in rep["owner_hold_gates"])
    assert rep["ready_for_public_push"] is False
    assert rep["gpu_touched"] is False

    p_req = subprocess.run(
        [sys.executable, "scripts/audit_release_readiness.py", "--require-public-ready"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_req.returncode == 4






def test_p1_multicolor_sort_top_level_prompt_and_mapping_checks() -> None:
    c2b = {"RedCube": "BinRight", "GreenCube": "BinLeft", "BlueCube": "BinCenter"}
    prompt = format_multicolor_sort_prompt(c2b)
    bin_rgb = same_color_bin_rgb(c2b)
    # Synthetic valid native-material receipt fields, not a physical qualification.
    shader_proof = {name: [list(TARGET_CUBE_COLORS_RGB[name])] for name in c2b}
    shader_proof.update({name: [list(rgb)] for name, rgb in bin_rgb.items()})
    base_rec = {
        "task_id": MULTICOLOR_SORT_TASK_ID,
        "accepted": True,
        "strict_passed": True,
        "strict_failure": None,
        "guard_failure": None,
        "row_guard_outcome": "pass",
        "contact_closure_verified": True,
        "seed": 972200,
        "prompt": prompt,
        "color_to_bin": dict(c2b),
        "evaluator_summary": {
            "reset_verified": True,
            "success": True,
            "failure": None,
            "terminal_phase": "multicolor_sort_home_settled",
            "prompt": prompt,
            "color_to_bin": dict(c2b),
            "color_match_contract": SAME_COLOR_CONTRACT,
            "bin_colors_rgb": bin_rgb,
            "native_shader_color_proof": shader_proof,
            "left_bilateral_grasp_verified": True,
            "right_bilateral_grasp_verified": True,
            "cross_arm_handover_verified": True,
            "cross_arm_handover_count": 1,
            "verified_handovers": [{"direction": "L->R", "cube": "RedCube"}],
            "wrong_bin_violations": 0,
            "distractor_contact_violations": 0,
            "collision_violations": 0,
            "distractor_max_disp_mm": 0.0,
            "distractor_max_ang_deg": 0.0,
            "camera_clearance_verified": True,
            "min_wrist_cam_clearance_m": 0.05,
            "per_cube_final_bin": dict(c2b),
        },
    }
    assert validate_multicolor_sort_stage1_record(base_rec, verify_npz_bytes=False)["ok"] is True
    bad_shader = json.loads(json.dumps(base_rec))
    bad_shader["evaluator_summary"]["native_shader_color_proof"]["BinRight"] = [[0.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="native shader material proof invalid"):
        validate_multicolor_sort_stage1_record(bad_shader, verify_npz_bytes=False)

    bad_prompt = json.loads(json.dumps(base_rec))
    bad_prompt["prompt"] = "tampered prompt text"
    with pytest.raises(ValueError, match="top-level prompt"):
        validate_multicolor_sort_stage1_record(bad_prompt, verify_npz_bytes=False)

    bad_c2b = json.loads(json.dumps(base_rec))
    bad_c2b["color_to_bin"] = {"RedCube": "BinLeft", "GreenCube": "BinRight", "BlueCube": "BinCenter"}
    with pytest.raises(ValueError, match="top-level color_to_bin"):
        validate_multicolor_sort_stage1_record(bad_c2b, verify_npz_bytes=False)


def test_tabletop_cube_grasp_constants_and_coop_native_seeds_990500_990503() -> None:
    from bimanual_so101.factory.contracts import canonical_so101_embodiment
    from bimanual_so101.factory import get_generator, get_task_spec
    from bimanual_so101.factory.task_evaluators import CooperativeStackTaskEvaluator
    from bimanual_so101.schedulegen.contracts import (
        LEFT_GRASP_CLOSED_RAD,
        RIGHT_GRASP_TIGHT_RAD,
        TABLETOP_CUBE_GRASP_CLOSED_RAD,
    )

    assert TABLETOP_CUBE_GRASP_CLOSED_RAD == pytest.approx(LEFT_GRASP_CLOSED_RAD)
    assert TABLETOP_CUBE_GRASP_CLOSED_RAD == pytest.approx(0.3480)
    assert RIGHT_GRASP_TIGHT_RAD == pytest.approx(0.3710)


    emb = canonical_so101_embodiment()
    task = get_task_spec("cooperative_stack_native_v0")
    gen = get_generator(task.default_generator_id)
    for i, seed in enumerate((990500, 990501, 990502, 990503)):
        cat = "nominal" if i == 0 else "randomized"
        art = gen.plan_episode(task, emb, seed, category=cat)
        assert art.cpu_gates_passed is True, f"seed {seed} failed CPU gates: {art.clearance_report}"
        assert art.eligible is True, f"seed {seed} ineligible"
        # Right-arm Phase 1 tabletop grasp commands 0.3480 rad (never 0.3710 rad)
        r_jaws = art.joint_targets_12d[:, 11]
        assert float(np.min(np.abs(r_jaws - TABLETOP_CUBE_GRASP_CLOSED_RAD))) < 1e-4

    ev = CooperativeStackTaskEvaluator(limits=emb.joint_limits_rad, adjacent=set())
    summary = ev.summary()
    assert "max_base_z_m" in summary and summary["max_base_z_m"] is None
    assert "max_right_pad_force_n" in summary and summary["max_right_pad_force_n"] == 0.0


def _make_synth_adaptive_checkpoint(
    ck_dir: Path,
    *,
    step: int,
    draws: int,
    phys_batch: int = 24,
    eff_batch: int = 96,
    precision: str = "bf16_fp32loss",
    kernel_mode: str = "fast_equiv",
    lr_scale_mode: str = "sqrt",
    seed: int = 1000,
    write_torch_state: bool = True,
) -> tuple[Path, str]:
    from bimanual_so101.policies.act_adaptive import (
        ACT_ADAPTIVE_CHECKPOINT_FILES,
        SCHEMA_ACT_ADAPTIVE_CHECKPOINT,
        compute_adaptive_hyperparams,
    )
    from bimanual_so101.policies.act_milestone import ACT_EXPECTED_ADAM_PARAM_STATES, digest_rng, sha256_file

    hp = compute_adaptive_hyperparams(eff_batch, lr_scale_mode=lr_scale_mode)
    ck_dir.mkdir(parents=True, exist_ok=True)
    for rel in sorted(ACT_ADAPTIVE_CHECKPOINT_FILES):
        fp = ck_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(f"synth-{step}-{rel}".encode("utf-8"))

    rng_sha = "0" * 64
    if write_torch_state:
        import torch

        rng_obj = {
            "python": __import__("random").getstate(),
            "numpy": {"kind": "MT19937", "keys": [0] * 624, "pos": 0, "has_gauss": 0, "cached_gaussian": 0.0},
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": [],
        }
        rng_sha = digest_rng(rng_obj)
        torch.save(rng_obj, ck_dir / "rng_state.pt")
        opt_state = {
            i: {"step": torch.tensor(step), "exp_avg": torch.zeros(1), "exp_avg_sq": torch.zeros(1)}
            for i in range(ACT_EXPECTED_ADAM_PARAM_STATES)
        }
        torch.save(
            {
                "optimizer": {"state": opt_state, "param_groups": []},
                "scheduler": {"draws_completed": draws, "num_updates": step},
                "ema": {"num_updates": step},
                "step": step,
                "sample_count": draws,
                "eff_batch": eff_batch,
                "phys_batch": phys_batch,
                "precision": precision,
                "kernel_mode": kernel_mode,
                "lr_scale_mode": lr_scale_mode,
            },
            ck_dir / "training_state.pt",
        )

    files = {rel: sha256_file(ck_dir / rel) for rel in sorted(ACT_ADAPTIVE_CHECKPOINT_FILES)}
    rcpt = {
        "schema": SCHEMA_ACT_ADAPTIVE_CHECKPOINT,
        "status": "complete",
        "step": step,
        "sample_count": draws,
        "eff_batch": eff_batch,
        "phys_batch": phys_batch,
        "grad_accum": eff_batch // phys_batch,
        "precision": precision,
        "kernel_mode": kernel_mode,
        "lr_scale_mode": lr_scale_mode,
        "lr_main_peak": float(hp["lr_main"]),
        "lr_backbone_peak": float(hp["lr_backbone"]),
        "drop_n_last_frames": 29,
        "chunk_size": 30,
        "exec_horizon": 8,
        "seed": seed,
        "rng_digest": rng_sha,
        "next_ids_head": list(range(eff_batch)),
        "strict_reload_state_dict_bitwise": True,
        "strict_reload_raw_ok": True,
        "strict_reload_ema_ok": True,
        "files": files,
    }
    rcpt_p = ck_dir / "checkpoint_receipt.json"
    rcpt_p.write_text(json.dumps(rcpt, indent=2) + "\n", encoding="utf-8")
    return ck_dir, sha256_file(rcpt_p)


@pytest.mark.sim_deps
def test_act_adaptive_module_selection_resume_and_eval_dispatch(tmp_path: Path) -> None:
    import torch

    from bimanual_so101.policies.act_adaptive import (
        ACT_ADAPTIVE_DEV8_SEEDS,
        DrawWSDScheduler,
        compute_adaptive_hyperparams,
        compute_fp32_act_loss_terms,
        plan_training_steps,
        select_act_adaptive_locked40_plan,
        validate_act_adaptive_locked40_binding,
        verify_act_adaptive_checkpoint,
        verify_act_adaptive_resume_state_cpu,
    )
    from bimanual_so101.policies.act_milestone import sha256_file

    # Hyperparams, step planning, DrawWSDScheduler roundtrip & mismatch rejection
    hp = compute_adaptive_hyperparams(96, lr_scale_mode="sqrt", target_draws=1_792_000)
    assert hp["total_updates"] == 18_667 and hp["final_short_draws"] == 64
    steps = plan_training_steps(0, 1_792_000, 24, 96)
    assert len(steps) == 18_667 and steps[-1]["micro_sizes"] == [24, 24, 16]

    class _Opt:
        def __init__(self, lrs: list[float]) -> None:
            self.param_groups = [{"lr": v} for v in lrs]

    o1 = _Opt([hp["lr_main"], hp["lr_backbone"]])
    s1 = DrawWSDScheduler(o1, warmup_draws=32_000, stable_draws=1_504_000, decay_draws=512_000, min_lr_ratio=0.1)
    assert o1.param_groups[0]["lr"] == pytest.approx(0.1 * hp["lr_main"])
    s1.step(1_792_000)
    assert o1.param_groups[0]["lr"] == pytest.approx(0.55 * hp["lr_main"])
    saved = s1.state_dict()
    o2 = _Opt([hp["lr_main"], hp["lr_backbone"]])
    s2 = DrawWSDScheduler(o2, warmup_draws=32_000, stable_draws=1_504_000, decay_draws=512_000, min_lr_ratio=0.1)
    s2.load_state_dict(saved)
    assert s2.draws_completed == 1_792_000
    bad_sd = dict(saved, warmup_draws=16_000)
    with pytest.raises(ValueError, match="warmup_draws"):
        s2.load_state_dict(bad_sd)

    # FP32 KL loss check: non-zero positive KL preserved (no BF16 cancel), NaN fails closed
    pred = torch.zeros(2, 30, 12)
    tgt = torch.ones(2, 30, 12)
    pad = torch.zeros(2, 30, dtype=torch.bool)
    loss, l1_v, kld_v = compute_fp32_act_loss_terms(pred, tgt, pad, torch.zeros(2, 32), torch.zeros(2, 32), 10.0)
    assert l1_v == pytest.approx(1.0) and kld_v == pytest.approx(0.0) and float(loss) == pytest.approx(1.0)
    _loss_s, _l1_s, kld_small = compute_fp32_act_loss_terms(pred, tgt, pad, torch.zeros(2, 32), torch.full((2, 32), -1e-2), 10.0)
    assert kld_small > 0.0
    with pytest.raises(ValueError, match="Non-finite kld_loss"):
        compute_fp32_act_loss_terms(pred, tgt, pad, torch.zeros(2, 32), torch.full((2, 32), float("nan")), 10.0)
    with pytest.raises(ValueError, match="Invalid l1_loss"):
        compute_fp32_act_loss_terms(torch.full((2, 30, 12), float("nan")), tgt, pad, torch.zeros(2, 32), torch.zeros(2, 32), 10.0)

    # 14-file checkpoint & CPU resume verification (+ tampered / cross-batch / bad Adam step rejections)
    ev_root = tmp_path / "ev_root"
    ck_1536, sha_1536 = _make_synth_adaptive_checkpoint(ev_root / "ckpt_1536k", step=16_000, draws=1_536_000)
    ck_1792, sha_1792 = _make_synth_adaptive_checkpoint(ev_root / "ckpt_1792k", step=18_667, draws=1_792_000)
    verify_act_adaptive_checkpoint(ck_1536, expected_step=16_000, expected_draws=1_536_000, expected_eff_batch=96)
    res_info = verify_act_adaptive_resume_state_cpu(
        ck_1536,
        start_draws=1_536_000,
        phys_batch=24,
        eff_batch=96,
        precision="bf16_fp32loss",
        kernel_mode="fast_equiv",
        lr_scale_mode="sqrt",
    )
    assert res_info["optimizer_states"] == 153 and res_info["scheduler_draws_completed"] == 1_536_000
    with pytest.raises(ValueError, match="eff_batch"):
        verify_act_adaptive_resume_state_cpu(
            ck_1536,
            start_draws=1_536_000,
            phys_batch=24,
            eff_batch=192,
            precision="bf16_fp32loss",
            kernel_mode="fast_equiv",
            lr_scale_mode="sqrt",
        )

    # Portable dev8 selection via module AND scripts/select_act_locked40.py --mode adaptive CLI
    def _write_dev(name: str, ck_sha: str, rw_ret: int, strict: int, pickup: int) -> tuple[Path, Path]:
        rows = [
            {"seed": s, "real_world_passed": i < rw_ret, "retreat_bonus": i < rw_ret}
            for i, s in enumerate(ACT_ADAPTIVE_DEV8_SEEDS)
        ]
        dev_doc = {
            "status": "completed",
            "phase": "dev8",
            "variant": "ema",
            "checkpoint_receipt_sha": ck_sha,
            "seed_contract": list(ACT_ADAPTIVE_DEV8_SEEDS),
            "cleanup_completed": True,
            "vram_guard": {"breached": False},
            "results": rows,
            "summary": {
                "strict_1050_success": strict,
                "rw_success": rw_ret,
                "guard_failure_count": 0,
                "rw_stage_counts": {"basket_settled": rw_ret, "handover": pickup, "lift": pickup, "pickup": pickup},
                "strict_stage_counts": {"placement": strict, "handover": pickup, "lift": pickup, "pickup": pickup},
            },
        }
        dp = ev_root / f"{name}.json"
        dp.write_text(json.dumps(dev_doc), encoding="utf-8")
        dep = ev_root / f"{name}_exit.json"
        dep.write_text(
            json.dumps(
                {
                    "status": "pass",
                    "exit_code": 0,
                    "cleanup_completed": True,
                    "receipt_sha": sha256_file(dp),
                    "after_vram_mib": 2500.0,
                }
            ),
            encoding="utf-8",
        )
        return dp, dep

    d1, de1 = _write_dev("dev8_1536k", sha_1536, 0, 0, 0)
    d2, de2 = _write_dev("dev8_1792k", sha_1792, 1, 1, 2)
    sel_out = ev_root / "selection_adaptive.json"
    p_sel = subprocess.run(
        [
            sys.executable,
            "scripts/select_act_locked40.py",
            "--mode",
            "adaptive",
            "--evidence-root",
            str(ev_root),
            "--adaptive-candidate",
            str(ck_1536),
            "ema",
            str(d1),
            str(de1),
            "--adaptive-candidate",
            str(ck_1792),
            "ema",
            str(d2),
            str(de2),
            "--out",
            str(sel_out),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_sel.returncode == 0, p_sel.stderr + p_sel.stdout
    sel_sha = sha256_file(sel_out)
    binding = validate_act_adaptive_locked40_binding(
        sel_out,
        evidence_root=ev_root,
        policy_path=ck_1792 / "pretrained_model_ema",
        expected_selection_sha=sel_sha,
    )
    assert binding["selected_step"] == 18_667 and binding["selected_variant"] == "ema"
    # Reject raw pretrained_model mismatch & tampered selection SHA
    with pytest.raises(ValueError, match="pretrained_model_ema"):
        validate_act_adaptive_locked40_binding(
            sel_out,
            evidence_root=ev_root,
            policy_path=ck_1792 / "pretrained_model",
            expected_selection_sha=sel_sha,
        )
    with pytest.raises(ValueError, match="SHA mismatch"):
        validate_act_adaptive_locked40_binding(
            sel_out,
            evidence_root=ev_root,
            policy_path=ck_1792 / "pretrained_model_ema",
            expected_selection_sha="f" * 64,
        )

    # Tampered checkpoint file SHA rejected
    (ck_1536 / "pretrained_model" / "config.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_act_adaptive_checkpoint(ck_1536, verify_files=True)


def test_eval_closed_loop_unselected_diagnostic_and_canonical_docs() -> None:
    p_diag = subprocess.run(
        [
            sys.executable,
            "scripts/eval_closed_loop.py",
            "--policy-type",
            "act",
            "--split",
            "locked40",
            "--plan-only",
            "--unselected-diagnostic",
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_diag.returncode == 0, p_diag.stderr + p_diag.stdout
    dp = json.loads(p_diag.stdout)
    assert dp["official_act_selection_required"] is False
    assert dp["unselected_diagnostic"] is True

    # Reject combining --unselected-diagnostic with --act-selection
    p_conflict = subprocess.run(
        [
            sys.executable,
            "scripts/eval_closed_loop.py",
            "--policy-type",
            "act",
            "--split",
            "locked40",
            "--unselected-diagnostic",
            "--act-selection",
            "dummy.json",
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_conflict.returncode != 0

    # Refuse --execute on ACT locked40 without selection or --unselected-diagnostic
    p_exec_refuse = subprocess.run(
        [sys.executable, "scripts/eval_closed_loop.py", "--policy-type", "act", "--split", "locked40", "--execute"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_exec_refuse.returncode != 0

    assert (REPO_ROOT / "docs/CLOUD_TRAINING.md").is_file()
    assert (REPO_ROOT / "docs/CORRECTIVE_DEMONSTRATIONS.md").is_file()

    # Regression: runner_v4_1 summary split status must not label unselected diagnostics official.
    from bimanual_so101.evaluation.runner_v4_1 import _resolve_benchmark_split_status

    assert _resolve_benchmark_split_status(policy_type="act", seeds=None, allow_unselected_diagnostic=True) == "diagnostic_unselected_locked40"
    assert _resolve_benchmark_split_status(policy_type="act", seeds=[], allow_unselected_diagnostic=True) == "diagnostic_unselected_locked40"
    assert _resolve_benchmark_split_status(policy_type="act", seeds=None, allow_unselected_diagnostic=False) == "official_locked40"
    assert _resolve_benchmark_split_status(policy_type="diffusion", seeds=None, allow_unselected_diagnostic=False) == "official_locked40"
    assert _resolve_benchmark_split_status(policy_type="act", seeds=[962100], allow_unselected_diagnostic=False) == "diagnostic_custom_or_dev"

    # Regression: no markdown bash backslash-continuation followed directly by a '#' comment line.
    checklist_lines = (REPO_ROOT / "docs/QUICKSTART.md").read_text(encoding="utf-8").splitlines()
    for idx in range(len(checklist_lines) - 1):
        if checklist_lines[idx].rstrip().endswith("\\"):
            assert not checklist_lines[idx + 1].lstrip().startswith("#"), (
                f"Bash continuation at line {idx + 1} breaks into comment line {idx + 2}"
            )
