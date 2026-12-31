"""CPU regression tests for Stage 1 and Stage 2 legacy reporting P0 fixes."""

from __future__ import annotations

import ast
import builtins
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import bimanual_so101.data.batched_factory as bf
from bimanual_so101.core.geometry import DEFAULT_ARM_LAYOUT_NAME
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    M16_CAMERA_KEYS,
    M16_IMAGE_HW,
    build_contract_for_profile,
)
from bimanual_so101.data.clean100_manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
BATCHED_FACTORY_PY = REPO_ROOT / "src" / "bimanual_so101" / "data" / "batched_factory.py"


def _load_contract_test_helpers() -> types.ModuleType:
    helper_path = Path(__file__).resolve().parent / "test_factory_contracts_and_profiles_cpu.py"
    spec = importlib.util.spec_from_file_location("_reporting_p0_contract_helpers", helper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _module_bindings(tree: ast.Module) -> set[str]:
    names = set(dir(builtins))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _collect_local_bindings(fn_node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> set[str]:
    names: set[str] = set()
    if hasattr(fn_node, "args"):
        args = fn_node.args
        for arg in args.posonlyargs + args.args + args.kwonlyargs:
            names.add(arg.arg)
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)

    def _walk(nodes: list[ast.AST]) -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                continue
            if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names.add(alias.asname or alias.name.split(".")[0])
                continue
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names.add(alias.asname or alias.name)
                continue
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                names.add(node.name)
            elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                names.update(node.names)
                continue
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.stmt, ast.expr, ast.excepthandler, ast.withitem, ast.match_case)):
                    _walk([child])

    _walk(list(fn_node.body))
    return names


def _find_unbound_names(node: ast.AST, scopes: list[set[str]], label: str = "") -> list[tuple[str, int, str]]:
    unbound: list[tuple[str, int, str]] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for expr in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
            unbound.extend(_find_unbound_names(expr, scopes, label))
        for dec in node.decorator_list:
            unbound.extend(_find_unbound_names(dec, scopes, label))
        fn_scopes = scopes + [_collect_local_bindings(node)]
        next_label = f"{label}.{node.name}" if label else node.name
        for stmt in node.body:
            unbound.extend(_find_unbound_names(stmt, fn_scopes, next_label))
        return unbound
    if isinstance(node, ast.ClassDef):
        for base in node.bases:
            unbound.extend(_find_unbound_names(base, scopes, label))
        for dec in node.decorator_list:
            unbound.extend(_find_unbound_names(dec, scopes, label))
        cls_scopes = scopes + [_collect_local_bindings(node)]
        next_label = f"{label}.{node.name}" if label else node.name
        for stmt in node.body:
            unbound.extend(_find_unbound_names(stmt, cls_scopes, next_label))
        return unbound
    if isinstance(node, ast.Lambda):
        lam_locals = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
        if node.args.vararg:
            lam_locals.add(node.args.vararg.arg)
        if node.args.kwarg:
            lam_locals.add(node.args.kwarg.arg)
        for expr in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
            unbound.extend(_find_unbound_names(expr, scopes, label))
        unbound.extend(_find_unbound_names(node.body, scopes + [lam_locals], f"{label}.<lambda>"))
        return unbound
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        comp_locals: set[str] = set()
        comp_scopes = scopes + [comp_locals]
        for gen in node.generators:
            unbound.extend(_find_unbound_names(gen.iter, comp_scopes, label))
            for sub in ast.walk(gen.target):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    comp_locals.add(sub.id)
            for if_expr in gen.ifs:
                unbound.extend(_find_unbound_names(if_expr, comp_scopes, label))
        if isinstance(node, ast.DictComp):
            unbound.extend(_find_unbound_names(node.key, comp_scopes, label))
            unbound.extend(_find_unbound_names(node.value, comp_scopes, label))
        else:
            unbound.extend(_find_unbound_names(node.elt, comp_scopes, label))
        return unbound
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return unbound
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        if not any(node.id in scope for scope in scopes):
            unbound.append((label, node.lineno, node.id))
        return unbound
    for child in ast.iter_child_nodes(node):
        unbound.extend(_find_unbound_names(child, scopes, label))
    return unbound


def test_scoped_ast_has_no_unbound_names_in_legacy_stage1_and_stage2() -> None:
    # Self-check that the auditor catches genuine unbound names.
    bad_tree = ast.parse("def _bad(x):\n    return x + missing_reporting_name\n")
    bad_hits = _find_unbound_names(bad_tree.body[0], [_module_bindings(bad_tree)])
    assert [name for _, _, name in bad_hits] == ["missing_reporting_name"]

    tree = ast.parse(BATCHED_FACTORY_PY.read_text(encoding="utf-8"))
    mod_scope = _module_bindings(tree)
    targets = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("run_stage1_batched_certification", "run_stage2_batched_render_and_export")
    }
    assert set(targets) == {"run_stage1_batched_certification", "run_stage2_batched_render_and_export"}
    for fn_name, fn_node in targets.items():
        assert _find_unbound_names(fn_node, [mod_scope]) == [], f"Unexpected unbound names in {fn_name}"

    s1_src = ast.get_source_segment(BATCHED_FACTORY_PY.read_text(encoding="utf-8"), targets["run_stage1_batched_certification"])
    assert s1_src is not None
    assert "planned_steps_per_lane" not in s1_src
    assert "t_max=t_max" in s1_src


def test_stage1_batch_timing_row_uses_t_max() -> None:
    row = bf._build_stage1_batch_timing_row(
        batch_idx=0,
        batch_size=1,
        accepted=1,
        t_max=826,
        wall_s=39.4314,
        total_vram_mib=8355.0,
    )
    assert row == {
        "batch_idx": 0,
        "batch_size": 1,
        "accepted": 1,
        "t_max": 826,
        "wall_s": 39.431,
        "total_vram_mib": 8355.0,
    }


def test_legacy_stage2_task_meta_canonical_and_custom_overrides() -> None:
    contract = build_contract_for_profile(ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
    cfg_canonical = SimpleNamespace(
        sim=object(),
        scene=object(),
        contract=contract,
        motor_profile="ov_physx_fallback",
        physics_backend="ov_physx",
        renderer_variant="ovrtx_pathtraced",
        environment_profile=ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        diagnostic_only=False,
    )
    meta = bf._build_legacy_stage2_task_meta(
        task_id="cube_handover_v1",
        contract=contract,
        cfg=cfg_canonical,
        height=M16_IMAGE_HW[0],
        width=M16_IMAGE_HW[1],
        renderer_variant="ovrtx_pathtraced",
        inter_env_checks=0,
        min_inter_env_mae_seen=999.0,
    )
    assert meta == {
        "task_id": "cube_handover_v1",
        "task_prompt": contract.task_prompt,
        "resolution_hw": [480, 480],
        "renderer_variant": "ovrtx_pathtraced",
        "arm_layout_preset": DEFAULT_ARM_LAYOUT_NAME,
        "home_pose_preset": contract.home_pose_preset,
        "overview_camera_preset": contract.camera_rig.overview.preset_id,
        "custom_camera_poses": {},
        "inter_env_checks": 0,
        "min_inter_env_mae": None,
    }

    custom_poses = {"overview": {"pos_m": [0.1, 0.2, 0.3], "rot_xyzw": [0.0, 0.0, 0.0, 1.0]}}
    cfg_override = SimpleNamespace(arm_layout_preset="custom_layout_v1", custom_camera_poses=custom_poses)
    meta_ov = bf._build_legacy_stage2_task_meta(
        task_id="cube_handover_v1",
        contract=contract,
        cfg=cfg_override,
        height=480,
        width=480,
        renderer_variant="ovrtx_pathtraced",
        inter_env_checks=2,
        min_inter_env_mae_seen=12.3456,
    )
    assert meta_ov["arm_layout_preset"] == "custom_layout_v1"
    assert meta_ov["custom_camera_poses"] == custom_poses
    assert meta_ov["inter_env_checks"] == 2
    assert meta_ov["min_inter_env_mae"] == 12.346
    meta_ov["custom_camera_poses"]["overview"]["extra"] = True
    assert "extra" not in custom_poses["overview"]


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def to(self, device: Any = None, dtype: Any = None) -> _FakeTensor:
        return _FakeTensor(self._arr.astype(dtype if dtype is not None else self._arr.dtype))

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self._arr.copy())

    def __getitem__(self, item: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[item])

    def __setitem__(self, item: Any, value: Any) -> None:
        self._arr[item] = value._arr if isinstance(value, _FakeTensor) else value

    def __iadd__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else np.asarray(other)
        self._arr = self._arr + rhs
        return self

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeArm:
    def __init__(self, joint_names: tuple[str, ...]) -> None:
        self.joint_names = list(joint_names)
        self.data = SimpleNamespace(joint_pos=_FakeTensor(np.zeros((1, 6), dtype=np.float32)))

    def write_joint_state_to_sim(self, q: _FakeTensor, qd: _FakeTensor) -> None:
        self.data.joint_pos = _FakeTensor(np.asarray(q.numpy(), dtype=np.float32).copy())


class _FakeRigidBody:
    def __init__(self) -> None:
        self.data = SimpleNamespace(root_state_w=_FakeTensor(np.zeros((1, 7), dtype=np.float32)))

    def write_root_link_pose_to_sim(self, pose: _FakeTensor) -> None:
        self.data.root_state_w = _FakeTensor(np.asarray(pose.numpy(), dtype=np.float32).copy())

    def write_root_com_velocity_to_sim(self, vel: _FakeTensor) -> None:
        _ = vel


class _FakeCamera:
    def __init__(self, rgb: np.ndarray) -> None:
        self.data = SimpleNamespace(output={"rgb": _FakeTensor(rgb)})

    def update(self, dt: float, force_recompute: bool = False) -> None:
        _ = (dt, force_recompute)


@pytest.mark.sim_deps
def test_run_stage2_batched_render_and_export_finalizes_task_override_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers = _load_contract_test_helpers()
    fake_usd = tmp_path / "synthetic.usd"
    fake_usd.write_bytes(b"synthetic_reporting_regression_usd_bytes")
    fake_sha = sha256_file(fake_usd)
    rp, _, good_doc = helpers._make_valid_stage1_receipt(tmp_path, steps=190, robot_usd_sha256=fake_sha)
    owner_p = helpers._make_synthetic_owner_bundle(tmp_path, rp, good_doc, fake_usd)
    # _make_valid_stage1_receipt stores a receipt-relative cert_npz_path.
    monkeypatch.chdir(tmp_path)

    # Bypass only external dual-asset USD file verification (not under test here);
    # keep validate_stage1_cert_gate, certified_records binding, MP4 encoding, contract
    # serialization, ffprobe, sha256 manifest, and dataset manifest real.
    stub_dual = {"schema_version": "synthetic_test_dual_asset_stub"}
    monkeypatch.setattr(bf, "check_stage1_dual_evidence", lambda *_a, **_kw: stub_dual)
    monkeypatch.setattr(bf, "verify_asset_contract", lambda *_a, **_kw: dict(stub_dual))
    monkeypatch.setattr(bf, "dual_asset_contract_digest", lambda *_a, **_kw: "0" * 64)
    monkeypatch.setattr(bf, "check_vram_budget", lambda *_a, **_kw: None)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.zeros = lambda shape, dtype=np.float32, device=None: _FakeTensor(np.zeros(shape, dtype=dtype))
    fake_torch.as_tensor = lambda arr, device=None: arr if isinstance(arr, _FakeTensor) else _FakeTensor(np.asarray(arr))

    class _FakeLaunchCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    class _FakeSimCtx:
        def __init__(self, _sim_cfg: Any) -> None:
            pass

        def reset(self) -> None:
            pass

        def forward(self) -> None:
            pass

        def render(self) -> None:
            pass

    h, w = int(M16_IMAGE_HW[0]), int(M16_IMAGE_HW[1])
    yy, xx = np.mgrid[0:h, 0:w]
    grad = np.stack(
        [
            ((xx * 180) // w + 40).astype(np.uint8),
            ((yy * 180) // h + 40).astype(np.uint8),
            np.full((h, w), 120, dtype=np.uint8),
        ],
        axis=-1,
    )
    rgb_batch = grad[None, ...]
    joint_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

    class _FakeScene:
        def __init__(self, _scene_cfg: Any) -> None:
            self.device = "cpu"
            self.env_origins = _FakeTensor(np.zeros((1, 3), dtype=np.float32))
            self._items: dict[str, Any] = {
                "left_arm": _FakeArm(joint_names),
                "right_arm": _FakeArm(joint_names),
                "cube": _FakeRigidBody(),
            }
            for i in range(5):
                self._items[f"Distractor_{i}"] = _FakeRigidBody()
            for cam in M16_CAMERA_KEYS:
                self._items[cam] = _FakeCamera(rgb_batch)

        def __getitem__(self, key: str) -> Any:
            return self._items[key]

        def write_data_to_sim(self) -> None:
            pass

    fake_isaaclab = types.ModuleType("isaaclab")
    fake_app = types.ModuleType("isaaclab.app")
    fake_app.launch_simulation = lambda _cfg, _args: _FakeLaunchCtx()
    fake_scene = types.ModuleType("isaaclab.scene")
    fake_scene.InteractiveScene = _FakeScene
    fake_sim = types.ModuleType("isaaclab.sim")
    fake_sim.SimulationContext = _FakeSimCtx

    fake_runtime = types.ModuleType("bimanual_so101.sim.newton_runtime")
    fake_runtime._to_numpy = lambda x: x.numpy() if isinstance(x, _FakeTensor) else np.asarray(x)
    fake_runtime.build_m16_closed_loop_scene_cfg = lambda **kw: SimpleNamespace(
        sim=object(),
        scene=object(),
        contract=build_contract_for_profile(kw["environment_profile"]),
        motor_profile=kw["motor_profile_name"],
        physics_backend=kw["physics_backend"],
        renderer_variant=kw["renderer_variant"],
        environment_profile=kw["environment_profile"],
        diagnostic_only=False,
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", fake_app)
    monkeypatch.setitem(sys.modules, "isaaclab.scene", fake_scene)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", fake_sim)
    monkeypatch.setitem(sys.modules, "bimanual_so101.sim.newton_runtime", fake_runtime)

    out_dir = tmp_path / "stage2_out"
    manifest = bf.run_stage2_batched_render_and_export(
        good_doc["certified_records"],
        out_dir,
        num_envs=1,
        render_warmup_frames=0,
        seed_ledger=good_doc["ledger"],
        robot_usd_path=fake_usd,
        stage1_receipt_path=rp,
        owner_receipt_path=owner_p,
        allow_noncanonical_robot_usd=True,
        verify_ffprobe=True,
        compute_sha256=True,
    )

    contract = build_contract_for_profile(ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
    expected_override = {
        "task_id": "cube_handover_v1",
        "task_prompt": contract.task_prompt,
        "resolution_hw": [480, 480],
        "renderer_variant": "ovrtx_pathtraced",
        "arm_layout_preset": DEFAULT_ARM_LAYOUT_NAME,
        "home_pose_preset": contract.home_pose_preset,
        "overview_camera_preset": contract.camera_rig.overview.preset_id,
        "custom_camera_poses": {},
        "inter_env_checks": 0,
        "min_inter_env_mae": None,
    }
    for base in (out_dir, out_dir / "lerobot_v3_dataset"):
        contract_doc = json.loads((base / "camera_and_action_contract.json").read_text(encoding="utf-8"))
        assert contract_doc["task_override"] == expected_override

    sha_doc = json.loads((out_dir / "sha256_manifest.json").read_text(encoding="utf-8"))
    assert len(sha_doc) == manifest["quality_checks"]["sha256_count"] > 0
    assert manifest["total_episodes"] == 1
    assert manifest["quality_checks"]["ffprobe_mismatches"] == 0
    assert (out_dir / "dataset_manifest.json").is_file()


@pytest.mark.sim_deps
def test_run_stage1_batched_certification_writes_receipt_with_planned_t_max_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real Stage 1 receipt generation on CPU with early guard stop (steps_executed=0 < planned t_max=12)."""
    from bimanual_so101.core.home_poses import home_pose_q_2x6
    from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW

    fake_usd = tmp_path / "synthetic_s1.usd"
    fake_usd.write_bytes(b"synthetic_stage1_reporting_usd_bytes")
    home_12 = home_pose_q_2x6("folded_home_v1").reshape(12).astype(np.float32)
    plan_npz = tmp_path / "planned_990101.npz"
    np.savez_compressed(plan_npz, joint_targets_12d=np.tile(home_12[None, :], (12, 1)))

    stub_dual = {"schema_version": "synthetic_test_dual_asset_stub"}
    monkeypatch.setattr(bf, "verify_asset_contract", lambda *_a, **_kw: dict(stub_dual))
    monkeypatch.setattr(bf, "dual_asset_contract_digest", lambda *_a, **_kw: "0" * 64)
    monkeypatch.setattr(bf, "check_vram_budget", lambda *_a, **_kw: 1234.0)
    monkeypatch.setattr(
        bf,
        "make_calibrated_model",
        lambda *_a, **_kw: (
            SimpleNamespace(
                base=np.eye(4, dtype=np.float64),
                limits=np.tile(np.array([[-3.14, 3.14]], dtype=np.float64), (12, 1)),
                adjacent={},
                tcp_pose=lambda _q, _base=None: np.eye(4, dtype=np.float64),
                fk=lambda _q, _base=None: {"wrist": np.eye(4, dtype=np.float64)},
            ),
            {"verified": True},
        ),
    )
    monkeypatch.setattr(bf, "_build_clutter_meta", lambda: ({}, {}))
    monkeypatch.setattr(bf, "_resolve_gripper_body_idx", lambda *_a, **_kw: 0)
    # Trigger early wrist-camera clearance stop at initial frame so steps_executed (0) != planned t_max (12).
    monkeypatch.setattr(
        bf,
        "_measure_wrist_cam_clearances",
        lambda *_a, **_kw: (np.array([0.005], dtype=np.float64), np.array([0.005], dtype=np.float64)),
    )
    monkeypatch.setattr(
        bf,
        "exact_contact_frames_batched_ov_physx",
        lambda _scene, indices, num_envs=1: {
            int(ei): (np.zeros((2, 2), dtype=np.float64), np.zeros(5, dtype=np.float64), (), {})
            for ei in indices
        },
    )
    monkeypatch.setattr(
        bf,
        "check_contact_closure_and_retention_guard",
        lambda *_a, **_kw: {"left_bilateral": False, "right_bilateral": False, "max_residual_n": 0.0},
    )

    class _S1FakeTensor(_FakeTensor):
        def unsqueeze(self, dim: int) -> _S1FakeTensor:
            return _S1FakeTensor(np.expand_dims(self._arr, axis=dim))

        def expand(self, *shape: int) -> _S1FakeTensor:
            return _S1FakeTensor(np.broadcast_to(self._arr, shape).copy())

        def clone(self) -> _S1FakeTensor:
            return _S1FakeTensor(self._arr.copy())

        def to(self, device: Any = None, dtype: Any = None) -> _S1FakeTensor:
            return _S1FakeTensor(self._arr.astype(dtype if dtype is not None else self._arr.dtype))

    class _S1FakeArm(_FakeArm):
        def __init__(self, joint_names: tuple[str, ...]) -> None:
            super().__init__(joint_names)
            self.data = SimpleNamespace(
                joint_pos=_S1FakeTensor(np.zeros((1, 6), dtype=np.float32)),
                joint_vel=_S1FakeTensor(np.zeros((1, 6), dtype=np.float32)),
                applied_torque=_S1FakeTensor(np.zeros((1, 6), dtype=np.float32)),
                gravity_compensation_forces=_S1FakeTensor(np.zeros((1, 6), dtype=np.float32)),
            )
            self.actuators = SimpleNamespace(
                target_command=SimpleNamespace(set_position_index=lambda value: None)
            )

        def write_joint_state_to_sim(self, q: _FakeTensor, qd: _FakeTensor) -> None:
            self.data.joint_pos = _S1FakeTensor(np.asarray(q.numpy(), dtype=np.float32).copy())
            self.data.joint_vel = _S1FakeTensor(np.asarray(qd.numpy(), dtype=np.float32).copy())

    class _S1FakeRigidBody(_FakeRigidBody):
        def __init__(self) -> None:
            self.data = SimpleNamespace(root_state_w=_S1FakeTensor(np.zeros((1, 13), dtype=np.float32)))

        def write_root_link_pose_to_sim(self, pose: _FakeTensor) -> None:
            st = np.zeros((1, 13), dtype=np.float32)
            st[:, :7] = np.asarray(pose.numpy(), dtype=np.float32)
            self.data.root_state_w = _S1FakeTensor(st)

    joint_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

    class _S1FakeScene:
        def __init__(self, _scene_cfg: Any) -> None:
            self.device = "cpu"
            self.env_origins = _S1FakeTensor(np.zeros((1, 3), dtype=np.float32))
            self._items = {
                "left_arm": _S1FakeArm(joint_names),
                "right_arm": _S1FakeArm(joint_names),
                "cube": _S1FakeRigidBody(),
            }

        def __getitem__(self, key: str) -> Any:
            return self._items[key]

        def write_data_to_sim(self) -> None:
            pass

    class _FakeRW:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.flags: dict[str, bool] = {}
            self.failure: str | None = None
            self.reset_verified = False
            self.final_contained_in_bin = False
            self.final_no_pad = False
            self.max_basket_settle_ticks = 0
            self.max_retreat_dwell_ticks = 0

        def reset(self, *_a: Any, **_kw: Any) -> None:
            pass

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.zeros = lambda shape, dtype=np.float32, device=None: _S1FakeTensor(np.zeros(shape, dtype=dtype))
    fake_torch.as_tensor = lambda arr, dtype=None, device=None: _S1FakeTensor(
        np.asarray(arr, dtype=dtype if dtype is not None else None)
    )

    class _FakeLaunchCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    class _FakeSimCtx:
        def __init__(self, _sim_cfg: Any) -> None:
            pass

        def reset(self) -> None:
            pass

        def forward(self) -> None:
            pass

    fake_isaaclab = types.ModuleType("isaaclab")
    fake_app = types.ModuleType("isaaclab.app")
    fake_app.launch_simulation = lambda _cfg, _args: _FakeLaunchCtx()
    fake_scene = types.ModuleType("isaaclab.scene")
    fake_scene.InteractiveScene = _S1FakeScene
    fake_sim = types.ModuleType("isaaclab.sim")
    fake_sim.SimulationContext = _FakeSimCtx

    fake_runtime = types.ModuleType("bimanual_so101.sim.newton_runtime")
    fake_runtime._load_realworld_evaluator_cls = lambda: _FakeRW
    fake_runtime._to_numpy = lambda x: x.numpy() if isinstance(x, _FakeTensor) else np.asarray(x)
    fake_runtime.build_m16_closed_loop_scene_cfg = lambda **kw: SimpleNamespace(
        sim=object(),
        scene=object(),
        motor_profile=SimpleNamespace(apply_live_gravity_comp=False),
    )

    fake_eval_bridge = types.ModuleType("bimanual_so101.sim.evaluator_bridge")
    fake_eval_bridge.make_frame = lambda **kw: SimpleNamespace(
        q=np.concatenate([kw["left"]["q"], kw["right"]["q"]]),
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", fake_app)
    monkeypatch.setitem(sys.modules, "isaaclab.scene", fake_scene)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", fake_sim)
    monkeypatch.setitem(sys.modules, "bimanual_so101.sim.newton_runtime", fake_runtime)
    monkeypatch.setitem(sys.modules, "bimanual_so101.sim.evaluator_bridge", fake_eval_bridge)

    cert_dir = tmp_path / "stage1_cert"
    planned_cases = [
        {
            "category": "cat1_normal",
            "seed": 990101,
            "npz_path": str(plan_npz),
            "cube_pose_xyz_xyzw": [-0.34, -0.04, 0.02, *QUAT_IDENTITY_XYZW],
            "distractor_placements": [],
        }
    ]
    res = bf.run_stage1_batched_certification(
        planned_cases,
        cert_dir,
        num_envs=1,
        settle_ticks=0,
        robot_usd_path=fake_usd,
        dual_asset_contract=stub_dual,
        profile_id="canonical_n1",
    )
    receipt_path = cert_dir / "stage1_cert_receipt.json"
    assert receipt_path.is_file()
    persisted = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert persisted == res
    assert persisted["timing"]["batch_timings"][0]["t_max"] == 12
    assert persisted["ledger"][0]["planned_steps"] == 12
    assert persisted["ledger"][0]["steps_executed"] == 0
    assert persisted["ledger"][0]["guard_failure"] == "wrist_camera_clearance_clip"
    assert persisted["accepted_count"] == 0


def test_repaired_n1_runbook_fresh_seed_990101_and_no_conflicts() -> None:
    from bimanual_so101.factory.config_loader import check_seed_pool_conflicts

    chk = check_seed_pool_conflicts([990101], purpose="fresh_generation")
    assert chk["ok"] is True
    assert chk["conflicts"] == []
    rb_text = (REPO_ROOT / "docs" / "RTX5090_QUALIFICATION_RUNBOOK.md").read_text(encoding="utf-8")
    assert "990101" in rb_text
    assert "fix/stage1-stage2-reporting-p0-rc-v2" in rb_text
    assert "67503f64" in rb_text
