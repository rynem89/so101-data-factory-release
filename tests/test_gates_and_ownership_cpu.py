"""CPU-only negative & positive tests for owner locks, caps, PGID reaping, gates, and USD builder.

Strictly zero GPU, zero simulator launch, zero rendering, zero training, zero downloads.
"""

from __future__ import annotations

from bimanual_so101.core.file_lock import acquire_file_lock, release_file_lock
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from bimanual_so101.data.batched_factory import load_stage1_cert_receipt
from bimanual_so101.evaluation.results_schema import validate_result_record
from bimanual_so101.policies.act_milestone import (
    ACT_CHECKPOINT_FILES,
    ACT_DEV4_SEEDS,
    ACT_EXPECTED_ADAM_PARAM_STATES,
    CLEAN100_FILE_COUNT,
    build_deterministic_sample_order,
    capture_rng,
    digest_rng,
    ids_digest,
    rank_act_dev4_rows,
    restore_rng,
    rng_probe,
    select_act_locked40_plan,
    sha256_file,
    verify_act_checkpoint,
    verify_act_checkpoint_resume_state_cpu,
    verify_act_optimizer_state,
    verify_clean100_dataset_and_backbone,
    verify_resnet18_backbone_cache,
)
from bimanual_so101.policies.diffusion_owner import (
    DIFFUSION_REQUIRED_CHECKPOINT_FILES,
    GateStopSignal,
    build_diffusion_tail_hooks,
    checkpoint_file_inventory,
    fork_diffusion_checkpoint_immutable,
    verify_diffusion_checkpoint,
    verify_diffusion_tail_lr_cpu,
)
from bimanual_so101.policies.diffusion_recipe import DiffusionTailSchedule
from bimanual_so101.sim.gpu_guard import (
    acquire_gpu_lock,
    enforce_live_gpu_guards,
    run_owned_gpu_subprocess,
)
from bimanual_so101.sim.robot_usd_builder import (
    bake_cooked_hulls_usd,
    compose_camera_usd,
    validate_cooked_hull,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cpu_env(**extra: str) -> dict[str, str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    env.update(extra)
    return env


def _run_py(*args: str, env_override: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(REPO_ROOT),
        env=_cpu_env(**(env_override or {})),
        capture_output=True,
        text=True,
        timeout=30.0,
    )


def _group_alive(pid: int) -> bool:
    if os.name == "nt":
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return str(int(pid)) in (proc.stdout or "")
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_acquire_gpu_lock_fails_closed_under_contention(tmp_path: Path) -> None:
    lock_file = tmp_path / "gpu.lock"
    with lock_file.open("a+") as held:
        acquire_file_lock(held.fileno(), blocking=False)
        try:
            with pytest.raises(TimeoutError, match="Timed out waiting"):
                with acquire_gpu_lock(str(lock_file), timeout_s=0.15, poll_interval_s=0.05):
                    pytest.fail("Lock should not have been acquired while held by another fd")
        finally:
            release_file_lock(held.fileno())


def test_enforce_live_gpu_guards_rejects_missing_go_empty_cuda_and_online(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    with pytest.raises(PermissionError, match="--explicit-go"):
        enforce_live_gpu_guards(execute=True, explicit_go=False, device="cuda:0")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(PermissionError, match="CUDA_VISIBLE_DEVICES"):
        enforce_live_gpu_guards(execute=True, explicit_go=True, device="cuda:0")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(PermissionError, match="HF_HUB_OFFLINE"):
        enforce_live_gpu_guards(execute=True, explicit_go=True, device="cuda:0", require_offline=True)


def test_owned_subprocess_reaps_pgid_on_vram_ram_wall_and_telemetry_failures(tmp_path: Path) -> None:
    child_code = "import os, time; open(os.environ['PID_OUT'], 'w').write(str(os.getpid())); time.sleep(30)"
    base_kwargs = dict(
        lock_timeout_s=1.0,
        poll_interval_s=0.05,
        check_conflicts=False,
        require_offline=True,
        require_idle_release=False,
        device="cpu",
    )

    scenarios = [
        ("vram_cap", lambda: (calls.append(1) or (1000.0 if len(calls) < 3 else 30000.0)), lambda: 32.0, 10.0, "VRAM cap"),
        ("ram_floor", lambda: 1000.0, lambda: (calls.append(1) or (32.0 if len(calls) < 3 else 2.0)), 10.0, "RAM hard floor"),
        ("wall_timeout", lambda: 1000.0, lambda: 32.0, 0.25, "wall budget"),
        ("telemetry_fail", lambda: (calls.append(1) or (1000.0 if len(calls) < 3 else (_ for _ in ()).throw(RuntimeError("smi down")))), lambda: 32.0, 10.0, "smi down"),
    ]
    for name, vram_fn, ram_fn, wall_s, expected_substr in scenarios:
        calls: list[int] = []
        pid_out = tmp_path / f"{name}.pid"
        res = run_owned_gpu_subprocess(
            [sys.executable, "-c", child_code],
            lock_path=tmp_path / f"{name}.lock",
            wall_s=wall_s,
            cap_vram_mib=28672.0,
            max_idle_vram_mib=4096.0,
            min_admission_ram_gib=16.0,
            hard_min_ram_gib=6.0,
            env={"PID_OUT": str(pid_out), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            vram_fn=vram_fn,
            ram_fn=ram_fn,
            **base_kwargs,
        )
        assert res["status"] == "hold", f"{name} unexpectedly passed: {res}"
        assert res["cleanup_completed"] is True, f"{name} failed PGID cleanup: {res}"
        assert expected_substr in str(res["error"]), f"{name} wrong error: {res['error']}"
        assert pid_out.is_file()
        child_pid = int(pid_out.read_text(encoding="utf-8").strip())
        assert not _group_alive(child_pid), f"{name} leaked child PGID {child_pid}"


@pytest.mark.sim_deps
def test_robot_usd_path_propagates_into_scene_cfg(tmp_path: Path) -> None:
    pytest.importorskip("isaaclab")
    from bimanual_so101.sim.newton_runtime import build_m16_closed_loop_scene_cfg

    custom_usd = (tmp_path / "custom_qualified_so101.usd").resolve()
    cfg = build_m16_closed_loop_scene_cfg(
        physics_backend="ov_physx",
        renderer_variant="none",
        motor_profile_name="ov_physx_fallback",
        num_envs=1,
        enable_cameras=False,
        enable_contacts=False,
        environment_profile="m16_hybrid_legacy_overhead_v1",
        robot_usd_path=custom_usd,
    )
    assert cfg.scene.left_arm.spawn.usd_path == str(custom_usd)
    assert cfg.scene.right_arm.spawn.usd_path == str(custom_usd)


def test_stage2_only_receipt_validation_positive_and_negative(tmp_path: Path) -> None:
    npz_file = tmp_path / "cert_ep0.npz"
    np.savez(npz_file, q_targets=np.zeros((10, 12), dtype=np.float32))
    receipt = tmp_path / "stage1_cert_receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "stage": "stage1_batched_cert",
                "certified_records": [{"seed": 940000, "category": "cat1_normal", "cert_npz_path": "cert_ep0.npz"}],
                "ledger": [{"seed": 940000, "accepted": True}],
            }
        ),
        encoding="utf-8",
    )
    recs, ledger = load_stage1_cert_receipt(receipt)
    assert len(recs) == 1 and recs[0]["cert_npz_path"] == str(npz_file.resolve())
    assert len(ledger) == 1

    ok_cli = _run_py("scripts/run_two_stage_factory.py", "--mode", "stage2_only", "--stage1-receipt", str(receipt))
    assert ok_cli.returncode == 0, ok_cli.stderr
    assert json.loads(ok_cli.stdout)["target"]["certified_count"] == 1

    # Negative: missing --stage1-receipt
    assert _run_py("scripts/run_two_stage_factory.py", "--mode", "stage2_only").returncode != 0
    # Negative: missing receipt file
    assert _run_py("scripts/run_two_stage_factory.py", "--mode", "stage2_only", "--stage1-receipt", str(tmp_path / "nope.json")).returncode != 0
    # Negative: empty certified_records
    empty_r = tmp_path / "empty_stage1.json"
    empty_r.write_text(json.dumps({"stage": "stage1_batched_cert", "certified_records": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no certified_records"):
        load_stage1_cert_receipt(empty_r)
    # Negative: missing referenced npz
    bad_npz = tmp_path / "bad_npz_stage1.json"
    bad_npz.write_text(
        json.dumps({"stage": "stage1_batched_cert", "certified_records": [{"seed": 1, "category": "cat1_normal", "cert_npz_path": "missing.npz"}]}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        load_stage1_cert_receipt(bad_npz)


@pytest.mark.sim_deps
def test_act_milestone_dataset_checkpoint_rng_and_cli_gates(tmp_path: Path) -> None:
    # Deterministic sample order & digest
    o1 = build_deterministic_sample_order(np.arange(100), 250, seed=1000)
    o2 = build_deterministic_sample_order(np.arange(100), 250, seed=1000)
    assert np.array_equal(o1, o2) and ids_digest(o1) == ids_digest(o2)

    # RNG capture/restore/probe invariance (if torch installed)
    torch = pytest.importorskip("torch")
    r0 = capture_rng()
    d0 = digest_rng(r0)
    p0 = rng_probe()
    assert digest_rng(capture_rng()) == d0
    _ = torch.rand(4)
    restore_rng(r0)
    assert rng_probe() == p0

    # Exact mode rejects arbitrary replacement 306-entry manifest; custom ablation checks files
    bad_ds = tmp_path / "ds"
    bad_ds.mkdir()
    bad_manifest = tmp_path / "m.json"
    bad_manifest.write_text(json.dumps({f"f{i}": "0" * 64 for i in range(CLEAN100_FILE_COUNT)}), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-canonical clean100 sha256 manifest"):
        verify_clean100_dataset_and_backbone(
            bad_ds, sha256_manifest_path=bad_manifest, verify_backbone=False, exact_benchmark=True
        )
    with pytest.raises(ValueError, match="Missing or symlinked dataset file"):
        verify_clean100_dataset_and_backbone(
            bad_ds, sha256_manifest_path=bad_manifest, verify_backbone=False, exact_benchmark=False
        )

    # Synthetic 8-file ACT checkpoint positive & negative checks
    ck = tmp_path / "001000"
    (ck / "pretrained_model").mkdir(parents=True)
    files_map: dict[str, str] = {}
    for rel in sorted(ACT_CHECKPOINT_FILES):
        fp = ck / rel
        fp.write_bytes(f"payload:{rel}".encode("utf-8"))
        files_map[rel] = sha256_file(fp)
    (ck / "checkpoint_receipt.json").write_text(
        json.dumps(
            {
                "schema": "act_native_milestone_checkpoint_v1",
                "status": "complete",
                "step": 1000,
                "batch": 8,
                "sample_count": 8000,
                "scheduler": None,
                "seed": 1000,
                "strict_reload_equal": True,
                "files": files_map,
            }
        ),
        encoding="utf-8",
    )
    assert verify_act_checkpoint(ck, expected_step=1000, expected_batch=8)["step"] == 1000

    # Tamper 1 byte -> fail closed
    (ck / "training_state.pt").write_bytes(b"TAMPERED")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_act_checkpoint(ck, expected_step=1000, expected_batch=8)

    # CLI fail-closed checks
    assert _run_py("scripts/train_act.py", "--execute").returncode != 0
    assert _run_py("scripts/train_act.py", "--execute", "--explicit-go").returncode != 0
    existing_out = tmp_path / "existing_act_out"
    existing_out.mkdir()
    p_exists = _run_py(
        "scripts/train_act.py",
        "--output-dir",
        str(existing_out),
        "--execute",
        "--explicit-go",
        env_override={"CUDA_VISIBLE_DEVICES": "0"},
    )
    assert p_exists.returncode != 0


def test_diffusion_owner_fork_tail_proof_and_cli_gates(tmp_path: Path) -> None:
    proof = verify_diffusion_tail_lr_cpu()
    assert proof["status"] == "PASS_CPU_TAIL_LR_PROOF"
    assert proof["peak_lr"] == 1.2e-5

    src_ck = tmp_path / "src_016000"
    for rel in DIFFUSION_REQUIRED_CHECKPOINT_FILES:
        fp = src_ck / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith("training_step.json"):
            fp.write_text(json.dumps({"step": 16000, "batch_size": 64}), encoding="utf-8")
        elif rel.endswith("scheduler_state.json"):
            fp.write_text(json.dumps({"last_epoch": 16000, "_last_lr": [0.0]}), encoding="utf-8")
        elif rel.endswith("train_config.json"):
            fp.write_text(json.dumps({"steps": 16000, "output_dir": str(tmp_path / "old_run")}), encoding="utf-8")
        else:
            fp.write_bytes(b"ok")
    src_inv_before = checkpoint_file_inventory(src_ck)
    assert verify_diffusion_checkpoint(src_ck, expected_step=16000)["step"] == 16000

    dst_run = tmp_path / "forked_run"
    fork_rec = fork_diffusion_checkpoint_immutable(src_ck, dst_run, step=16000)
    assert fork_rec["no_hardlinks"] is True
    assert fork_rec["source_immutable"] is True
    assert checkpoint_file_inventory(src_ck) == src_inv_before
    # Refuse overwrite
    with pytest.raises(FileExistsError):
        fork_diffusion_checkpoint_immutable(src_ck, dst_run, step=16000)

    # CLI fail-closed checks
    assert _run_py("scripts/train_diffusion.py", "--cpu-proof-tail").returncode == 0
    assert _run_py("scripts/train_diffusion.py", "--execute").returncode != 0
    assert _run_py("scripts/train_diffusion.py", "--execute", "--explicit-go").returncode != 0


@pytest.mark.sim_deps
def test_robot_usd_builder_hull_validation_and_bake_no_overwrite(tmp_path: Path) -> None:
    # Closed outward regular tetrahedron
    verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    indices: list[int] = []
    polys = []
    for f in faces:
        p0, p1, p2 = (np.asarray(verts[i], dtype=float) for i in f)
        n = np.cross(p1 - p0, p2 - p0)
        n = n / np.linalg.norm(n)
        d = -float(np.dot(n, p0))
        polys.append({"index_base": len(indices), "num_vertices": 3, "plane": [float(n[0]), float(n[1]), float(n[2]), d]})
        indices.extend(f)
    good_hull = {"vertices": verts, "indices": indices, "polygons": polys}
    res, n_edges = validate_cooked_hull(good_hull)
    assert res < 1e-12 and n_edges == 6

    # Open hull fails closed
    with pytest.raises(ValueError, match="closed 2-manifold"):
        validate_cooked_hull({"vertices": verts, "indices": indices[:-3], "polygons": polys[:-1]})

    # Inverted normal fails closed
    bad_polys = [dict(polys[0], plane=[-x for x in polys[0]["plane"]]), *polys[1:]]
    with pytest.raises(ValueError, match="outward"):
        validate_cooked_hull({"vertices": verts, "indices": indices, "polygons": bad_polys})

    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    base_usd = tmp_path / "base.usda"
    stage = Usd.Stage.CreateNew(str(base_usd))
    root = stage.DefinePrim("/so101_new_calib", "Xform")
    stage.SetDefaultPrim(root)
    mesh_prim = UsdGeom.Mesh.Define(stage, "/so101_new_calib/base/collisions/col0")
    mesh_prim.GetPointsAttr().Set(verts)
    mesh_prim.GetFaceVertexCountsAttr().Set([3, 3, 3, 3])
    mesh_prim.GetFaceVertexIndicesAttr().Set(indices)
    stage.GetRootLayer().Save()

    hull_json = tmp_path / "col0_hulls.json"
    hull_json.write_text(json.dumps([good_hull]), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "hulls": [
                    {
                        "body": "base",
                        "path": "/World/envs/env_0/Left_Robot/base/collisions/col0",
                        "raw_hull_file": "col0_hulls.json",
                        "raw_hull_sha256": hashlib.sha256(hull_json.read_bytes()).hexdigest(),
                        "cooked_hull_count": 1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_usd = tmp_path / "baked.usda"
    report = bake_cooked_hulls_usd(base_usd, manifest, out_usd, expected_hull_count=1)
    assert report["total_hulls"] == 1
    reopened = Usd.Stage.Open(str(out_usd))
    assert reopened.GetPrimAtPath("/so101_new_calib/base/collisions/col0").GetAttribute("physics:approximation").Get() == "convexHull"
    # Refuse overwrite
    with pytest.raises(FileExistsError):
        bake_cooked_hulls_usd(base_usd, manifest, out_usd, expected_hull_count=1)


def test_results_schema_rejects_fabricated_scores_on_non_verified_records() -> None:
    base = {
        "schema_version": "benchmark_result_v1",
        "record_id": "act_test",
        "policy_family": "act",
        "environment_domain": "simulation",
        "environment_profile": "m16_hybrid_legacy_overhead_v1",
        "status": "milestone_1k_no_score",
        "dataset": {},
        "model": {},
        "training": {},
        "evaluation": {"locked40": None},
        "evidence_citations": [],
    }
    assert validate_result_record(base) == []

    bad = {**base, "evaluation": {"locked40": [{"checkpoint_id": "fake"}]}}
    assert any("must not contain locked40" in e for e in validate_result_record(bad))

    bad_domain = {**base, "environment_domain": "physical"}
    assert any("must be 'simulation'" in e for e in validate_result_record(bad_domain))

    m8 = {**base, "status": "milestone_8k_no_score"}
    assert validate_result_record(m8) == []
    assert any("must not contain locked40" in e for e in validate_result_record({**m8, "evaluation": {"locked40": [{"checkpoint_id": "fake"}]}}))


def _make_tetra_hull(scale: float = 1.0, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[dict, list[tuple[float, float, float]], list[int]]:
    ox, oy, oz = offset
    verts_t = [
        (ox, oy, oz),
        (ox + scale, oy, oz),
        (ox, oy + scale, oz),
        (ox, oy, oz + scale),
    ]
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    indices: list[int] = []
    polys = []
    for f in faces:
        p0, p1, p2 = (np.asarray(verts_t[i], dtype=float) for i in f)
        n = np.cross(p1 - p0, p2 - p0)
        n = n / np.linalg.norm(n)
        d = -float(np.dot(n, p0))
        polys.append({"index_base": len(indices), "num_vertices": 3, "plane": [float(n[0]), float(n[1]), float(n[2]), d]})
        indices.extend(f)
    hull = {"vertices": [list(v) for v in verts_t], "indices": indices, "polygons": polys}
    return hull, verts_t, indices


def _mesh_geom_sha(prim) -> str:
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    h = hashlib.sha256()
    for attr in (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr()):
        h.update(np.asarray(attr.Get()).tobytes())
    return h.hexdigest()


@pytest.mark.sim_deps
def test_robot_usd_builder_stage_a_to_c_external_reference_multi_hull(tmp_path: Path) -> None:
    Gf = pytest.importorskip("pxr.Gf")
    Sdf = pytest.importorskip("pxr.Sdf")
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    UsdPhysics = pytest.importorskip("pxr.UsdPhysics")
    UsdShade = pytest.importorskip("pxr.UsdShade")

    hull0, verts0, idx0 = _make_tetra_hull(scale=1.0, offset=(0.0, 0.0, 0.0))
    hull1, _verts1, _idx1 = _make_tetra_hull(scale=0.5, offset=(0.2, 0.1, 0.0))

    # Build synthetic standard.usda with VariantSets and nested collider mesh.
    std_path = tmp_path / "standard.usda"
    std_stage = Usd.Stage.CreateNew(str(std_path))
    std_root = std_stage.DefinePrim("/so101_new_calib", "Xform")
    std_stage.SetDefaultPrim(std_root)
    for vname, vval in (("Physics", "PhysX"), ("Robot", "Robot"), ("Sensor", "None")):
        vs = std_root.GetVariantSets().AddVariantSet(vname)
        vs.AddVariant(vval)
        vs.SetVariantSelection(vval)
    std_stage.DefinePrim("/so101_new_calib/base", "Xform")
    std_stage.DefinePrim("/so101_new_calib/gripper", "Xform")
    std_stage.DefinePrim("/so101_new_calib/gripper/visuals", "Xform")
    col = UsdGeom.Mesh.Define(std_stage, "/so101_new_calib/base/collisions/col0")
    col.GetPointsAttr().Set(verts0)
    col.GetFaceVertexCountsAttr().Set([3, 3, 3, 3])
    col.GetFaceVertexIndicesAttr().Set(idx0)
    col.AddTranslateOp().Set(Gf.Vec3d(0.01, 0.02, 0.03))
    col.GetPrim().CreateAttribute("primvars:st", Sdf.ValueTypeNames.Float2Array).Set([(0.0, 0.0)] * 4)
    col.GetPrim().CreateAttribute("normals", Sdf.ValueTypeNames.Normal3fArray).Set([(0.0, 0.0, 1.0)] * 4)
    col.GetPrim().CreateAttribute("physics:testTag", Sdf.ValueTypeNames.String).Set("orig_spec")
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    std_stage.GetRootLayer().Save()

    # Build synthetic sysid.usda with VariantSets, housing bound to CamMat (no physics), and pinhole camera.
    sysid_path = tmp_path / "sysid.usda"
    sysid_stage = Usd.Stage.CreateNew(str(sysid_path))
    sysid_root = sysid_stage.DefinePrim("/so101_new_calib", "Xform")
    sysid_stage.SetDefaultPrim(sysid_root)
    for vname, vval in (("Physics", "physx"), ("Robot", "robot"), ("Sensor", "sensors")):
        vs = sysid_root.GetVariantSets().AddVariantSet(vname)
        vs.AddVariant(vval)
        vs.SetVariantSelection(vval)
    sysid_stage.DefinePrim("/so101_new_calib/Looks", "Scope")
    mat = UsdShade.Material.Define(sysid_stage, "/so101_new_calib/Looks/CamMat")
    housing = UsdGeom.Mesh.Define(sysid_stage, "/so101_new_calib/gripper/visuals/camera_mount")
    housing.GetPointsAttr().Set(verts0)
    housing.GetFaceVertexCountsAttr().Set([3, 3, 3, 3])
    housing.GetFaceVertexIndicesAttr().Set(idx0)
    UsdShade.MaterialBindingAPI.Apply(housing.GetPrim()).Bind(mat)
    cam = UsdGeom.Camera.Define(sysid_stage, "/so101_new_calib/gripper/wowrobo_2MP_camera")
    cam.GetFocalLengthAttr().Set(8.0)
    cam.GetHorizontalApertureAttr().Set(20.955)
    cam.GetVerticalApertureAttr().Set(20.955)
    cam.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.05, -0.05))
    sysid_stage.GetRootLayer().Save()

    # Stage A: compose_camera_usd -> nested collider exists composed, NOT in root layer.
    stage_a_out = tmp_path / "robotstudio_camera.usda"
    stage_a_rep = compose_camera_usd(std_path, sysid_path, stage_a_out)
    assert stage_a_rep["benchmark_physics_unchanged"] is True
    stage_a_sha_before = sha256_file(stage_a_out)
    opened_a = Usd.Stage.Open(str(stage_a_out))
    composed_col = opened_a.GetPrimAtPath("/so101_new_calib/base/collisions/col0")
    assert composed_col and composed_col.IsValid()
    assert opened_a.GetRootLayer().GetPrimAtPath("/so101_new_calib/base/collisions/col0") is None

    # Stage C: bake 2 distinct hulls onto composed referenced collider prim.
    hulls_file = tmp_path / "col0_2hulls.json"
    hulls_file.write_text(json.dumps([hull0, hull1]), encoding="utf-8")
    manifest = tmp_path / "manifest_2hulls.json"
    manifest.write_text(
        json.dumps(
            {
                "hulls": [
                    {
                        "body": "base",
                        "path": "/World/envs/env_0/Left_Robot/base/collisions/col0",
                        "source_mesh_sha256": _mesh_geom_sha(composed_col),
                        "raw_hull_file": "col0_2hulls.json",
                        "raw_hull_sha256": sha256_file(hulls_file),
                        "cooked_hull_count": 2,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_baked = tmp_path / "baked_multi.usda"
    bake_rep = bake_cooked_hulls_usd(stage_a_out, manifest, out_baked, expected_hull_count=2)
    assert bake_rep["total_hulls"] == 2
    assert sha256_file(stage_a_out) == stage_a_sha_before

    reopened = Usd.Stage.Open(str(out_baked))
    p0 = reopened.GetPrimAtPath("/so101_new_calib/base/collisions/col0")
    p1 = reopened.GetPrimAtPath("/so101_new_calib/base/collisions/col0_physx_native_001")
    assert p0 and p0.IsValid() and p1 and p1.IsValid()
    for p in (p0, p1):
        assert p.GetAttribute("physics:approximation").Get() == "convexHull"
        assert p.GetAttribute("physics:testTag").Get() == "orig_spec"
        assert tuple(p.GetAttribute("xformOp:translate").Get()) == pytest.approx((0.01, 0.02, 0.03))
        assert not p.HasAttribute("primvars:st")
        assert not p.GetAttribute("normals").HasAuthoredValue()
        assert p.GetAttribute("normals").Get() is None
    pts0 = np.asarray(UsdGeom.Mesh(p0).GetPointsAttr().Get(), dtype=float)
    pts1 = np.asarray(UsdGeom.Mesh(p1).GetPointsAttr().Get(), dtype=float)
    assert not np.allclose(pts0, pts1)
    assert reopened.GetPrimAtPath("/so101_new_calib/gripper/wowrobo_2MP_camera/pinhole").IsValid()


@pytest.mark.sim_deps
def test_diffusion_tail_native_resume_wrapper_positive_and_negative(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    tail = DiffusionTailSchedule()
    proof = verify_diffusion_tail_lr_cpu(tail)
    assert proof["torch_lambda_lr_verified"] is True
    assert proof["native_resume_wrapper_verified"] is True

    def _make(_cfg, _pol):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.Adam([p], lr=tail.base_lr)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _e: 1.0)
        return opt, sch

    # Positive resume at 16000 and mid-tail 20000
    for start_step in (16000, 20000):
        start_lr = tail.lr_at(start_step)

        def _resume_ok(_cfg, _acc, _pol, opt, sch, _ema, _s=start_step, _lr=start_lr):
            sch.load_state_dict(
                {
                    "base_lrs": [tail.base_lr],
                    "last_epoch": _s,
                    "_step_count": _s + 1,
                    "_last_lr": [_lr],
                    "lr_lambdas": [None],
                }
            )
            opt.param_groups[0]["lr"] = _lr

        p_make, p_resume, p_ckpt = build_diffusion_tail_hooks(
            original_make=_make,
            original_resume=_resume_ok,
            original_last=lambda _ck: None,
            expected_start_step=start_step,
            gate_stop_step=start_step + 4000 if start_step == 16000 else None,
            tail=tail,
        )
        opt, sch = p_make(None, None)
        assert sch.state_dict()["lr_lambdas"] == [None]
        p_resume(None, None, None, opt, sch, object())
        opt.step()
        sch.step()
        assert float(opt.param_groups[0]["lr"]) == pytest.approx(tail.lr_at(start_step + 1), abs=1e-13)

        if start_step == 16000:
            gate_step = 20000
            ck_dir = tmp_path / f"{gate_step:06d}"
            for rel in DIFFUSION_REQUIRED_CHECKPOINT_FILES:
                fp = ck_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                if rel.endswith("training_step.json"):
                    fp.write_text(json.dumps({"step": gate_step, "batch_size": 64}), encoding="utf-8")
                elif rel.endswith("scheduler_state.json"):
                    fp.write_text(json.dumps({"last_epoch": gate_step, "_last_lr": [tail.lr_at(gate_step)]}), encoding="utf-8")
                else:
                    fp.write_bytes(b"ok")
            with pytest.raises(GateStopSignal):
                p_ckpt(ck_dir)
            assert (ck_dir / "CONTINUATION_LR_TAIL_RECEIPT.json").is_file()

    # Negative cases: clobbered lambda, ema=None, wrong last_epoch, wrong LR
    def _resume_clobber(_cfg, _acc, _pol, opt, sch, _ema):
        sch.load_state_dict({"base_lrs": [tail.base_lr], "last_epoch": 16000, "_step_count": 16001, "_last_lr": [0.0], "lr_lambdas": [None]})
        opt.param_groups[0]["lr"] = 0.0
        sch.lr_lambdas = [lambda _e: 1.0]

    cm, cr, _ = build_diffusion_tail_hooks(original_make=_make, original_resume=_resume_clobber, original_last=lambda _: None, expected_start_step=16000, gate_stop_step=None, tail=tail)
    o, s = cm(None, None)
    with pytest.raises(RuntimeError, match="lambda override was lost"):
        cr(None, None, None, o, s, object())

    def _resume_base(_cfg, _acc, _pol, opt, sch, _ema, epoch=16000, lr=0.0):
        sch.load_state_dict({"base_lrs": [tail.base_lr], "last_epoch": epoch, "_step_count": epoch + 1, "_last_lr": [lr], "lr_lambdas": [None]})
        opt.param_groups[0]["lr"] = lr

    cm, cr, _ = build_diffusion_tail_hooks(original_make=_make, original_resume=_resume_base, original_last=lambda _: None, expected_start_step=16000, gate_stop_step=None, tail=tail)
    o, s = cm(None, None)
    with pytest.raises(RuntimeError, match="Expected EMA"):
        cr(None, None, None, o, s, None)

    cm, cr, _ = build_diffusion_tail_hooks(original_make=_make, original_resume=lambda c, a, p, o, s, e: _resume_base(c, a, p, o, s, e, epoch=15999, lr=0.0), original_last=lambda _: None, expected_start_step=16000, gate_stop_step=None, tail=tail)
    o, s = cm(None, None)
    with pytest.raises(RuntimeError, match="last_epoch mismatch"):
        cr(None, None, None, o, s, object())

    cm, cr, _ = build_diffusion_tail_hooks(original_make=_make, original_resume=lambda c, a, p, o, s, e: _resume_base(c, a, p, o, s, e, epoch=16000, lr=1e-4), original_last=lambda _: None, expected_start_step=16000, gate_stop_step=None, tail=tail)
    o, s = cm(None, None)
    with pytest.raises(RuntimeError, match="Resume LR mismatch"):
        cr(None, None, None, o, s, object())


def test_exact_clean100_manifest_pin_backbone_and_custom_ablation_gates(tmp_path: Path) -> None:
    forged = tmp_path / "forged_manifest.json"
    forged.write_text(json.dumps({f"f{i}": "0" * 64 for i in range(CLEAN100_FILE_COUNT)}), encoding="utf-8")

    # Diffusion exact mode refuses --skip-dataset-sha256 and forged manifest
    assert _run_py("scripts/train_diffusion.py", "--skip-dataset-sha256", "--dry-run").returncode != 0
    assert _run_py("scripts/train_diffusion.py", "--sha256-manifest", str(forged), "--dry-run").returncode != 0

    # Diffusion custom ablation succeeds and marks non-comparable
    diff_custom = _run_py("scripts/train_diffusion.py", "--skip-dataset-sha256", "--custom-ablation", "--dry-run")
    assert diff_custom.returncode == 0, diff_custom.stderr
    diff_payload = json.loads(diff_custom.stdout)
    assert diff_payload["benchmark_mode"] == "custom_ablation"
    assert diff_payload["exact_clean100_verified"] is False
    assert diff_payload["non_comparable_to_clean100_benchmark"] is True
    assert diff_payload["verify_pretrained_backbone"] is True

    # ACT exact mode refuses --allow-custom-steps, forged manifest, and B16 continuation >= 8K
    assert _run_py("scripts/train_act.py", "--allow-custom-steps", "--start", "0", "--target", "100", "--dry-run").returncode != 0
    assert _run_py("scripts/train_act.py", "--sha256-manifest", str(forged), "--dry-run").returncode != 0
    assert _run_py("scripts/train_act.py", "--start", "8000", "--target", "16000", "--resume", "dummy", "--batch-size", "16", "--dry-run").returncode != 0

    # Backbone cache check rejects missing and wrong-SHA files
    with pytest.raises(ValueError, match="not found"):
        verify_resnet18_backbone_cache(tmp_path / "missing_resnet18.pth")
    bad_bb = tmp_path / "bad_resnet18.pth"
    bad_bb.write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="SHA mismatch"):
        verify_resnet18_backbone_cache(bad_bb)


def test_owned_subprocess_runs_post_idle_before_lock_release_on_failure(tmp_path: Path) -> None:
    # Scenario A: child exits non-zero; lock must STILL be held during post-idle verification.
    lock_a = tmp_path / "a.lock"
    calls_a = 0
    lock_held_during_post_idle = False

    def _vram_a() -> float:
        nonlocal calls_a, lock_held_during_post_idle
        calls_a += 1
        if calls_a == 1:
            return 1000.0
        # Called during await_gpu_idle after child exits/reaped
        with lock_a.open("a+") as probe_fd:
            try:
                acquire_file_lock(probe_fd.fileno(), blocking=False)
            except BlockingIOError:
                lock_held_during_post_idle = True
            else:
                release_file_lock(probe_fd.fileno())
                lock_held_during_post_idle = False
        return 1200.0

    res_a = run_owned_gpu_subprocess(
        [sys.executable, "-c", "import sys; sys.exit(3)"],
        lock_path=lock_a,
        lock_timeout_s=1.0,
        wall_s=5.0,
        cap_vram_mib=28672.0,
        max_idle_vram_mib=4096.0,
        min_admission_ram_gib=16.0,
        hard_min_ram_gib=6.0,
        poll_interval_s=0.05,
        env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        require_offline=True,
        require_idle_release=True,
        post_idle_timeout_s=2.0,
        vram_fn=_vram_a,
        ram_fn=lambda: 32.0,
        check_conflicts=False,
        device="cpu",
    )
    assert lock_held_during_post_idle is True
    assert res_a["status"] == "hold"
    assert res_a["pgid_reaped"] is True
    assert res_a["post_idle_verified"] is True
    assert res_a["cleanup_completed"] is True
    assert res_a["after_vram_mib"] == 1200.0

    # Scenario B: VRAM stuck high after child failure -> post_idle_verified False, cleanup_completed False
    lock_b = tmp_path / "b.lock"
    calls_b = 0

    def _vram_b() -> float:
        nonlocal calls_b
        calls_b += 1
        return 1000.0 if calls_b == 1 else 12000.0

    res_b = run_owned_gpu_subprocess(
        [sys.executable, "-c", "import sys; sys.exit(3)"],
        lock_path=lock_b,
        lock_timeout_s=1.0,
        wall_s=5.0,
        cap_vram_mib=28672.0,
        max_idle_vram_mib=4096.0,
        min_admission_ram_gib=16.0,
        hard_min_ram_gib=6.0,
        poll_interval_s=0.05,
        env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        require_offline=True,
        require_idle_release=True,
        post_idle_timeout_s=0.15,
        vram_fn=_vram_b,
        ram_fn=lambda: 32.0,
        check_conflicts=False,
        device="cpu",
    )
    assert res_b["status"] == "hold"
    assert res_b["pgid_reaped"] is True
    assert res_b["post_idle_verified"] is False
    assert res_b["cleanup_completed"] is False
    assert "not verified" in str(res_b["post_idle_error"])


@pytest.mark.sim_deps
def test_act_multistage_32k_adam153_and_dev4_selection_gates(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    good_state = {
        "state": {
            i: {
                "step": torch.tensor(8000.0),
                "exp_avg": torch.zeros(2),
                "exp_avg_sq": torch.ones(2),
            }
            for i in range(ACT_EXPECTED_ADAM_PARAM_STATES)
        }
    }
    assert verify_act_optimizer_state(good_state, expected_step=8000)["optimizer_states"] == 153
    with pytest.raises(ValueError, match="count mismatch"):
        verify_act_optimizer_state({"state": dict(list(good_state["state"].items())[:152])}, expected_step=8000)
    bad_step = {"state": {**good_state["state"], 0: {"step": torch.tensor(7999.0), "exp_avg": torch.zeros(2), "exp_avg_sq": torch.ones(2)}}}
    with pytest.raises(ValueError, match="step mismatch"):
        verify_act_optimizer_state(bad_step, expected_step=8000)
    bad_nan = {"state": {**good_state["state"], 0: {"step": torch.tensor(8000.0), "exp_avg": torch.tensor([float("nan"), 0.0]), "exp_avg_sq": torch.ones(2)}}}
    with pytest.raises(ValueError, match="Non-finite"):
        verify_act_optimizer_state(bad_nan, expected_step=8000)

    # Synthetic 8-file checkpoint with real torch training_state.pt (153 states) & rng_state.pt
    ck = tmp_path / "008000"
    (ck / "pretrained_model").mkdir(parents=True)
    for rel in sorted(ACT_CHECKPOINT_FILES):
        if rel in ("training_state.pt", "rng_state.pt"):
            continue
        (ck / rel).write_bytes(f"p:{rel}".encode("utf-8"))
    torch.save({"optimizer": good_state, "scheduler": None, "step": 8000, "sample_count": 64000}, ck / "training_state.pt")
    rng_snap = capture_rng()
    torch.save(rng_snap, ck / "rng_state.pt")
    files_map = {rel: sha256_file(ck / rel) for rel in sorted(ACT_CHECKPOINT_FILES)}
    (ck / "checkpoint_receipt.json").write_text(
        json.dumps(
            {
                "schema": "act_native_milestone_checkpoint_v1",
                "status": "complete",
                "step": 8000,
                "batch": 8,
                "sample_count": 64000,
                "scheduler": None,
                "seed": 1000,
                "strict_reload_equal": True,
                "rng_digest": digest_rng(rng_snap),
                "files": files_map,
            }
        ),
        encoding="utf-8",
    )
    proof = verify_act_checkpoint_resume_state_cpu(ck, expected_step=8000, expected_batch=8)
    assert proof["optimizer_states"] == 153 and proof["every_adam_step"] == 8000

    # Helper to construct synthetic 5-milestone lineage bundles
    def _dev_rows(rw_retreat_n: int, basket_only_n: int, strict_n: int, guards_n: int = 0) -> list[dict]:
        rows = []
        for idx, seed in enumerate(ACT_DEV4_SEEDS):
            rwr = idx < rw_retreat_n
            bo = (not rwr) and (idx < rw_retreat_n + basket_only_n)
            rw = rwr or bo
            st = idx < strict_n
            rows.append(
                {
                    "seed": seed,
                    "real_world_passed": rw,
                    "retreat_bonus": rwr,
                    "strict_passed": st,
                    "rw_stages": {"basket_settled": rw, "retreat_bonus": rwr, "handover": rw, "lift": rw, "pickup": rw},
                    "strict_stages": {"placement": st, "handover": st, "lift": st, "pickup": st},
                    "guard_failure": "torque" if idx < guards_n else None,
                }
            )
        return rows

    def _write_cand(step: int, status: str, rows: list[dict] | None) -> tuple[str, str, str, str, str]:
        d = tmp_path / f"cand_{step}"
        d.mkdir(parents=True, exist_ok=True)
        ck_rec_p = d / "checkpoint_receipt.json"
        ck_rec_p.write_text(json.dumps({"step": step}), encoding="utf-8")
        ck_sha = sha256_file(ck_rec_p)
        owner_p = d / "owner_receipt.json"
        owner_p.write_text(json.dumps({"status": "pass", "phase_exit": 0, "cleanup_completed": True, "after_vram_mib": 2500.0, "target": step, "checkpoint": str(d), "checkpoint_receipt_sha": ck_sha}), encoding="utf-8")
        owner_sha = sha256_file(owner_p)
        prefix_p = d / "prefix.json"
        prefix_body = {"schema": "act_native_prefix_v1", "status": status, "checkpoint_receipt_sha": ck_sha, "owner_sha": owner_sha, "cleanup_completed": True, "native_reset_verified": True, "no_step_proof": True, "vram_guard": {"breached": False}, "runner_sha": "rsha"}
        if status == "policy_terminal":
            prefix_body["terminal_control"] = 3
        prefix_p.write_text(json.dumps(prefix_body), encoding="utf-8")
        prefix_sha = sha256_file(prefix_p)
        pex_p = d / "prefix.exit.json"
        pex_p.write_text(json.dumps({"receipt_sha": prefix_sha, "cleanup_completed": True, "after_vram_mib": 2500.0, "evaluator_sha": "rsha", "exit_code": 4 if status == "policy_terminal" else 0, "status": "policy_terminal" if status == "policy_terminal" else "pass"}), encoding="utf-8")
        if status == "policy_terminal":
            return (str(owner_p), str(prefix_p), str(pex_p), "-", "-")
        dev_p = d / "dev4.json"
        dev_p.write_text(json.dumps({"schema": "act_native_dev4_v1", "status": "completed", "total": 4, "checkpoint_receipt_sha": ck_sha, "owner_sha": owner_sha, "cleanup_completed": True, "vram_guard": {"breached": False}, "results": rows}), encoding="utf-8")
        dex_p = d / "dev4.exit.json"
        dex_p.write_text(json.dumps({"status": "pass", "exit_code": 0, "cleanup_completed": True, "after_vram_mib": 2500.0, "receipt_sha": sha256_file(dev_p)}), encoding="utf-8")
        return (str(owner_p), str(prefix_p), str(pex_p), str(dev_p), str(dex_p))

    # 8K: policy_terminal; 16K: 4 basket-only (0 RW+retreat!); 24K: 2 RW+retreat / 1 strict;
    # 28K: 2 RW+retreat / 2 strict; 32K: exact tie with 28K -> 28K (earlier) must win.
    groups = [
        _write_cand(8000, "policy_terminal", None),
        _write_cand(16000, "prefix_pass", _dev_rows(0, 4, 0)),
        _write_cand(24000, "prefix_pass", _dev_rows(2, 0, 1)),
        _write_cand(28000, "prefix_pass", _dev_rows(2, 0, 2)),
        _write_cand(32000, "prefix_pass", _dev_rows(2, 0, 2)),
    ]
    sel = select_act_locked40_plan(groups, verify_checkpoint_files=False)
    assert sel["status"] == "selected"
    assert sel["selected_step"] == 28000
    assert sel["locked40_untouched_at_selection"] is True
    assert sel["diagnostic_only"] is True and sel["checkpoint_files_verified"] is False
    from bimanual_so101.policies.act_milestone import validate_act_locked40_binding
    diag_plan = tmp_path / "synthetic_diagnostic.json"
    diag_plan.write_text(json.dumps(sel), encoding="utf-8")
    with pytest.raises(ValueError, match="requires non-diagnostic full checkpoint verification"):
        validate_act_locked40_binding(diag_plan, evidence_root=tmp_path,
            policy_path=tmp_path / "dummy", expected_selection_sha=sha256_file(diag_plan))


    # Negative: retreat_bonus without real_world_passed rejected
    bad_rows = _dev_rows(1, 0, 0)
    bad_rows[0]["real_world_passed"] = False
    with pytest.raises(ValueError, match="retreat_bonus without real_world_passed"):
        rank_act_dev4_rows(bad_rows)

    # Negative: missing milestone rejected
    with pytest.raises(ValueError, match="All scheduled milestones"):
        select_act_locked40_plan(groups[:4], verify_checkpoint_files=False)

    # All-zero dev4 -> hold_no_meaningful_dev_progress
    zero_groups = [_write_cand(s, "prefix_pass", _dev_rows(0, 0, 0)) for s in (8000, 16000, 24000, 28000, 32000)]
    hold = select_act_locked40_plan(zero_groups, verify_checkpoint_files=False)
    assert hold["status"] == "hold_no_meaningful_dev_progress" and hold["selected_step"] is None
