"""Pure-CPU unit and fail-closed tests for multi-object Stage 1 reset drop clearance."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW
from bimanual_so101.data import batched_factory as bf
from bimanual_so101.data.clean100_manifest import sha256_file
from bimanual_so101.factory.config_loader import check_seed_pool_conflicts
from bimanual_so101.factory.contracts import canonical_so101_embodiment
from bimanual_so101.factory.tasks import get_task_spec
from bimanual_so101.factory.tasks.bimanual_cube_sort import BimanualIKSortGenerator


def test_resolve_stage1_task_reset_drop_clearance_fail_closed() -> None:
    assert bf.resolve_stage1_task_reset_drop_clearance_m(0) == 0.0
    assert bf.resolve_stage1_task_reset_drop_clearance_m(6) == pytest.approx(0.015)
    assert bf.resolve_stage1_task_reset_drop_clearance_m(12) == pytest.approx(0.015)
    assert bf.resolve_stage1_task_reset_drop_clearance_m(np.int64(12)) == pytest.approx(0.015)
    assert bf.STAGE1_TASK_RESET_DROP_CLEARANCE_M > 0.0109

    for bad in (-1, -12, True, False, 1.5, "12", None, 1, 2, 3, 4, 5):
        with pytest.raises(ValueError):
            bf.resolve_stage1_task_reset_drop_clearance_m(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(("task_id", "expected_ticks"), [
    ("multicolor_cube_sort_v1", 12),
    ("cooperative_stack_native_v0", 12),
])
def test_native_stage1_resolves_task_reset_duration_before_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, task_id: str, expected_ticks: int,
) -> None:
    observed = []
    resolve = bf.resolve_stage1_task_reset_drop_clearance_m

    def check_duration(ticks: int) -> float:
        observed.append(ticks)
        return resolve(ticks)

    monkeypatch.setattr(bf, "resolve_stage1_task_reset_drop_clearance_m", check_duration)
    with pytest.raises(ValueError, match="requires valid non-trivial 64-hex"):
        bf.run_stage1_task_batched_certification(
            [{"seed": 990950}], task_id=task_id, cert_dir=tmp_path, num_envs=1,
        )
    assert observed == [expected_ticks]


def test_build_reset_object_poses_diverse_randomized_sort_seeds() -> None:
    task = get_task_spec("bimanual_cube_sort_v1")
    emb = canonical_so101_embodiment()
    gen = BimanualIKSortGenerator()
    seeds = list(range(990900, 990910)) + list(range(990920, 990926))
    assert check_seed_pool_conflicts(seeds, purpose="fresh_generation")["ok"] is True

    init_objs: list[dict[str, np.ndarray]] = []
    for seed in seeds[:6]:
        art = gen.plan_episode(task, emb, seed, category="randomized")
        assert art.eligible is True
        raw_objs = art.scene_params["objects_init_xyzw"]
        init_objs.append({k: np.asarray(v, dtype=np.float64) for k, v in raw_objs.items()})

    snapshot = {k: v.copy() for k, v in init_objs[0].items()}

    # N=2 full batch and N=4 full batch with settle_ticks=12 add +0.015 m Z clearance.
    for n_envs, b_sz in ((2, 2), (4, 4), (2, 1), (4, 2)):
        for oname in ("RedCubeLeft", "BlueCubeRight"):
            out = bf._build_stage1_task_reset_object_poses(
                init_objs[:b_sz],
                oname,
                n_envs=n_envs,
                b_sz=b_sz,
                settle_ticks=12,
            )
            assert out.shape == (n_envs, 7)
            assert out.dtype == np.float32
            for ei in range(n_envs):
                ref_i = ei if ei < b_sz else 0
                ref = init_objs[ref_i][oname]
                np.testing.assert_allclose(out[ei, :2], ref[:2].astype(np.float32), atol=1e-7)
                assert float(out[ei, 2]) == pytest.approx(float(ref[2]) + 0.015, abs=1e-6)
                np.testing.assert_allclose(out[ei, 3:7], ref[3:7].astype(np.float32), atol=1e-7)

    # settle_ticks=0 keeps exact resting Z for CPU-only synthetic tests.
    out0 = bf._build_stage1_task_reset_object_poses(
        init_objs[:2],
        "RedCubeLeft",
        n_envs=2,
        b_sz=2,
        settle_ticks=0,
    )
    assert float(out0[0, 2]) == pytest.approx(0.020, abs=1e-6)
    assert float(out0[1, 2]) == pytest.approx(0.020, abs=1e-6)

    # Input poses are never mutated.
    for k, v in snapshot.items():
        np.testing.assert_array_equal(init_objs[0][k], v)

    # Fail-closed input validation.
    with pytest.raises(ValueError):
        bf._build_stage1_task_reset_object_poses(init_objs[:2], "RedCubeLeft", n_envs=0, b_sz=0, settle_ticks=12)
    with pytest.raises(ValueError):
        bf._build_stage1_task_reset_object_poses(init_objs[:2], "RedCubeLeft", n_envs=2, b_sz=0, settle_ticks=12)
    with pytest.raises(ValueError):
        bf._build_stage1_task_reset_object_poses(init_objs[:2], "RedCubeLeft", n_envs=2, b_sz=3, settle_ticks=12)
    with pytest.raises(ValueError):
        bf._build_stage1_task_reset_object_poses(init_objs[:1], "RedCubeLeft", n_envs=2, b_sz=2, settle_ticks=12)
    with pytest.raises(ValueError):
        bf._build_stage1_task_reset_object_poses(init_objs[:2], "RedCubeLeft", n_envs=2, b_sz=2, settle_ticks=3)

    bad_cases = [
        np.array([np.nan, -0.04, 0.02, 0.0, 0.0, 0.0, 1.0]),
        np.array([-0.34, np.inf, 0.02, 0.0, 0.0, 0.0, 1.0]),
        np.array([-0.34, -0.04, 0.02, 0.0, 0.0, 1.0]),
        np.array([-0.34, -0.04, 0.02, 0.0, 0.0, 0.0, 0.5]),
    ]
    for bad_pose in bad_cases:
        with pytest.raises(ValueError):
            bf._build_stage1_task_reset_object_poses(
                [{"RedCubeLeft": bad_pose}],
                "RedCubeLeft",
                n_envs=1,
                b_sz=1,
                settle_ticks=12,
            )


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def numpy(self) -> np.ndarray:
        return self._arr

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self._arr.copy())

    def cpu(self) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return self

    def __getitem__(self, item: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[item])

    def __setitem__(self, item: Any, value: Any) -> None:
        self._arr[item] = value._arr if isinstance(value, _FakeTensor) else value

    def __iadd__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else np.asarray(other)
        self._arr = self._arr + rhs
        return self


class _FakeArm:
    def __init__(self, joint_names: tuple[str, ...], n_envs: int) -> None:
        self.joint_names = list(joint_names)
        self.data = SimpleNamespace(
            joint_pos=_FakeTensor(np.zeros((n_envs, 6), dtype=np.float32)),
            joint_vel=_FakeTensor(np.zeros((n_envs, 6), dtype=np.float32)),
            applied_torque=_FakeTensor(np.zeros((n_envs, 6), dtype=np.float32)),
            computed_torque=_FakeTensor(np.zeros((n_envs, 6), dtype=np.float32)),
            gravity_compensation_forces=_FakeTensor(np.zeros((n_envs, 6), dtype=np.float32)),
        )
        self.actuators = SimpleNamespace(
            target_command=SimpleNamespace(
                set_position_index=lambda value: None,
                set_effort_index=lambda value: None,
            )
        )

    def write_joint_state_to_sim(self, q: _FakeTensor, qd: _FakeTensor) -> None:
        self.data.joint_pos = _FakeTensor(np.asarray(q.numpy(), dtype=np.float32).copy())
        self.data.joint_vel = _FakeTensor(np.asarray(qd.numpy(), dtype=np.float32).copy())


class _FakeDropRigidBody:
    def __init__(self, n_envs: int, name: str, writes_log: list[tuple[str, np.ndarray]]) -> None:
        self._n_envs = n_envs
        self._name = name
        self._writes_log = writes_log
        self._written_pose = np.zeros((n_envs, 7), dtype=np.float32)
        self.data = SimpleNamespace(root_state_w=_FakeTensor(np.zeros((n_envs, 13), dtype=np.float32)))

    def write_root_link_pose_to_sim(self, pose: _FakeTensor) -> None:
        arr = np.asarray(pose.numpy(), dtype=np.float32).copy()
        self._writes_log.append((self._name, arr.copy()))
        self._written_pose = arr
        st = np.zeros((self._n_envs, 13), dtype=np.float32)
        st[:, :7] = arr
        self.data.root_state_w = _FakeTensor(st)

    def write_root_com_velocity_to_sim(self, vel: _FakeTensor) -> None:
        _ = vel

    def settle_to_table(self, *, drop_clearance_m: float, slot1_dx_m: float = 0.0, slot1_dyaw_deg: float = 0.0) -> None:
        st = np.zeros((self._n_envs, 13), dtype=np.float32)
        st[:, :7] = self._written_pose.copy()
        st[:, 2] = st[:, 2] - np.float32(drop_clearance_m) - np.float32(1e-6)
        if self._n_envs > 1 and (slot1_dx_m != 0.0 or slot1_dyaw_deg != 0.0):
            st[1, 0] += np.float32(slot1_dx_m)
            if slot1_dyaw_deg != 0.0:
                half = 0.5 * np.deg2rad(float(slot1_dyaw_deg))
                s, c = float(np.sin(half)), float(np.cos(half))
                x2, y2, z2, w2 = [float(v) for v in st[1, 3:7]]
                q_rot = np.array([c * x2 - s * y2, c * y2 + s * x2, c * z2 + s * w2, c * w2 - s * z2], dtype=np.float64)
                st[1, 3:7] = (q_rot / np.linalg.norm(q_rot)).astype(np.float32)
        self.data.root_state_w = _FakeTensor(st)


def _make_sort_planned_cases(tmp_path: Path, seeds: list[int]) -> list[dict[str, Any]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    task = get_task_spec("bimanual_cube_sort_v1")
    emb = canonical_so101_embodiment()
    gen = BimanualIKSortGenerator()
    cases: list[dict[str, Any]] = []
    for seed in seeds:
        art = gen.plan_episode(task, emb, seed, category="randomized")
        assert art.eligible is True
        jt = np.asarray(art.joint_targets_12d, dtype=np.float32)
        # Keep mock rollout concise while using genuine randomized object poses & hashes.
        jt_short = np.ascontiguousarray(jt[:8])
        npz_p = tmp_path / f"sort_seed{seed}.npz"
        np.savez_compressed(npz_p, joint_targets_12d=jt_short)
        jt_sha = hashlib.sha256(jt_short.tobytes()).hexdigest()
        cases.append(
            {
                "category": "randomized",
                "seed": int(seed),
                "task_id": "bimanual_cube_sort_v1",
                "generator_id": art.generator_id,
                "npz_path": str(npz_p),
                "npz_sha256": sha256_file(npz_p),
                "joint_targets_sha256": jt_sha,
                "scheduled_ticks": int(jt_short.shape[0]),
                "scene_digest": art.scene_digest,
                "template_scene_digest": art.template_scene_digest,
                "embodiment_digest": art.embodiment_digest,
                "applied_overrides": dict(art.applied_overrides),
                "scene_params": dict(art.scene_params),
                "objects_init_xyzw": {k: list(v) for k, v in art.scene_params["objects_init_xyzw"].items()},
            }
        )
    return cases


@pytest.fixture(scope="module")
def _cached_sort_cases(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    return _make_sort_planned_cases(tmp_path_factory.mktemp("sort_plans"), [990920, 990921, 990922, 990923])


@pytest.mark.parametrize(
    "mode,slot1_dx_m,slot1_dyaw_deg",
    [
        ("clean_settle", 0.0, 0.0),
        ("drift_pos_fail", 0.002004, 0.0),
        ("drift_yaw_fail", 0.0, 1.15),
        ("bad_settle_ticks", 0.0, 0.0),
    ],
)
@pytest.mark.sim_deps
def test_run_stage1_task_batched_certification_reset_drop_and_fail_closed_mock_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cached_sort_cases: list[dict[str, Any]],
    mode: str,
    slot1_dx_m: float,
    slot1_dyaw_deg: float,
) -> None:
    fake_usd = tmp_path / "synthetic_sort.usd"
    fake_usd.write_bytes(b"synthetic_sort_reset_drop_usd_bytes")
    stub_dual = {"schema_version": "synthetic_test_dual_asset_stub"}
    launch_calls = {"count": 0}
    writes_log: list[tuple[str, np.ndarray]] = []
    origins_np = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.25]], dtype=np.float32)
    joint_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    n_envs = 2

    cases = [dict(c) for c in _cached_sort_cases]
    monkeypatch.setattr(bf, "verify_asset_contract", lambda *_a, **_kw: dict(stub_dual))
    monkeypatch.setattr(bf, "dual_asset_contract_digest", lambda *_a, **_kw: "0" * 64)
    monkeypatch.setattr(bf, "check_vram_budget", lambda *_a, **_kw: None)
    monkeypatch.setattr(bf, "_resolve_gripper_body_idx", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        bf,
        "_measure_wrist_cam_clearances",
        lambda *_a, **_kw: (np.full(n_envs, 0.18), np.full(n_envs, 0.18)),
    )

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.float32 = np.float32
    fake_torch.zeros = lambda shape, dtype=np.float32, device=None: _FakeTensor(np.zeros(shape, dtype=dtype))
    fake_torch.as_tensor = lambda arr, dtype=None, device=None: _FakeTensor(
        np.asarray(arr, dtype=dtype if dtype is not None else None)
    )

    class _FakeLaunchCtx:
        def __enter__(self) -> None:
            launch_calls["count"] += 1
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    active_bodies: list[_FakeDropRigidBody] = []

    class _FakeSimCtx:
        def __init__(self, _sim_cfg: Any) -> None:
            self._settle_applied = False

        def reset(self) -> None:
            pass

        def forward(self) -> None:
            self._settle_applied = False

        def step(self, render: bool = False) -> None:
            _ = render
            if not self._settle_applied:
                for rb in active_bodies:
                    rb.settle_to_table(
                        drop_clearance_m=bf.STAGE1_TASK_RESET_DROP_CLEARANCE_M,
                        slot1_dx_m=slot1_dx_m,
                        slot1_dyaw_deg=slot1_dyaw_deg,
                    )
                self._settle_applied = True

    class _FakeScene:
        def __init__(self, _scene_cfg: Any) -> None:
            self.device = "cpu"
            self.env_origins = _FakeTensor(origins_np.copy())
            red = _FakeDropRigidBody(n_envs, "RedCubeLeft", writes_log)
            blue = _FakeDropRigidBody(n_envs, "BlueCubeRight", writes_log)
            active_bodies.extend([red, blue])
            self._items = {
                "left_arm": _FakeArm(joint_names, n_envs),
                "right_arm": _FakeArm(joint_names, n_envs),
                "red_cube_left": red,
                "blue_cube_right": blue,
            }

        def __getitem__(self, key: str) -> Any:
            return self._items[key]

        def write_data_to_sim(self) -> None:
            pass

        def update(self, dt: float) -> None:
            _ = dt

    fake_isaaclab = types.ModuleType("isaaclab")
    fake_app = types.ModuleType("isaaclab.app")
    fake_app.launch_simulation = lambda _cfg, _args: _FakeLaunchCtx()
    fake_scene = types.ModuleType("isaaclab.scene")
    fake_scene.InteractiveScene = _FakeScene
    fake_sim = types.ModuleType("isaaclab.sim")
    fake_sim.SimulationContext = _FakeSimCtx

    fake_runtime = types.ModuleType("bimanual_so101.sim.newton_runtime")
    fake_runtime._to_numpy = lambda x: x.numpy() if isinstance(x, _FakeTensor) else np.asarray(x)

    fake_dual = types.ModuleType("bimanual_so101.core.dual_assets")

    class _FakeModel:
        def tcp_pose(self, _q: np.ndarray, _base: Any = None) -> np.ndarray:
            mat = np.eye(4, dtype=np.float64)
            mat[:3, 3] = np.array([0.1, 0.1, 0.2], dtype=np.float64)
            return mat

        def fk(self, _q: np.ndarray, _base: Any = None) -> dict[str, np.ndarray]:
            mat = np.eye(4, dtype=np.float64)
            mat[:3, 3] = np.array([0.05, 0.05, 0.15], dtype=np.float64)
            return {"wrist": mat}

    fake_dual.make_calibrated_model = lambda *_a, **_kw: (_FakeModel(), {"synthetic": True})
    monkeypatch.setattr(bf, "make_calibrated_model", fake_dual.make_calibrated_model)

    fake_layouts = types.ModuleType("bimanual_so101.core.arm_layouts")
    fake_layouts.configure_model_for_arm_layout = lambda *_a, **_kw: (np.eye(4), np.eye(4))
    monkeypatch.setattr(bf, "configure_model_for_arm_layout", fake_layouts.configure_model_for_arm_layout, raising=False)

    fake_tsb = types.ModuleType("bimanual_so101.sim.task_scene_builders")
    fake_tsb.BIMANUAL_SORT_LEFT_PAD_NOMINAL_XY = (-0.17, -0.02)
    fake_tsb.BIMANUAL_SORT_RIGHT_PAD_NOMINAL_XY = (0.17, -0.02)
    fake_tsb.build_task_native_scene_cfg = lambda *_a, **_kw: SimpleNamespace(
        sim=object(),
        scene=object(),
        motor_profile=SimpleNamespace(apply_live_gravity_comp=False),
        object_attr_map={"RedCubeLeft": "red_cube_left", "BlueCubeRight": "blue_cube_right"},
        contact_bindings=(),
        dynamic_prims=("RedCubeLeft", "BlueCubeRight"),
        static_prims=("Table", "LeftTargetPad", "RightTargetPad"),
    )
    fake_tsb.exact_task_contact_frames_batched_ov_physx = lambda _scene, active_idx, *_a, **_kw: {
        int(ei): (
            {
                "RedCubeLeft": np.zeros((2, 2), dtype=np.float64),
                "BlueCubeRight": np.zeros((2, 2), dtype=np.float64),
            },
            {("RedCubeLeft", "Table"): 0.4905, ("BlueCubeRight", "Table"): 0.4905},
            (),
            {"table": 0.0},
        )
        for ei in active_idx
    }

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", fake_app)
    monkeypatch.setitem(sys.modules, "isaaclab.scene", fake_scene)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", fake_sim)
    monkeypatch.setitem(sys.modules, "bimanual_so101.sim.newton_runtime", fake_runtime)
    monkeypatch.setitem(sys.modules, "bimanual_so101.core.dual_assets", fake_dual)
    monkeypatch.setitem(sys.modules, "bimanual_so101.core.arm_layouts", fake_layouts)
    monkeypatch.setitem(sys.modules, "bimanual_so101.sim.task_scene_builders", fake_tsb)

    if mode == "bad_settle_ticks":
        with pytest.raises(ValueError, match="too small for safe contact-clearing reset drop"):
            bf.run_stage1_task_batched_certification(
                cases,
                task_id="bimanual_cube_sort_v1",
                cert_dir=tmp_path / "cert_bad",
                num_envs=n_envs,
                settle_ticks=3,
                robot_usd_path=fake_usd,
                dual_asset_contract=stub_dual,
                source="cpu_unit_test",
                plan_bundle_manifest_sha256="a" * 64,
            )
        assert launch_calls["count"] == 0
        return

    res = bf.run_stage1_task_batched_certification(
        cases,
        task_id="bimanual_cube_sort_v1",
        cert_dir=tmp_path / f"cert_{mode}",
        num_envs=n_envs,
        settle_ticks=12,
        robot_usd_path=fake_usd,
        dual_asset_contract=stub_dual,
        source="cpu_unit_test",
        plan_bundle_manifest_sha256="a" * 64,
    )
    assert launch_calls["count"] == 1
    assert res["control_evidence"]["settle_ticks"] == 12
    assert res["control_evidence"]["reset_drop_clearance_m"] == pytest.approx(0.015)

    # Every batch wrote z = 0.020 + 0.015 + origin_z for both objects.
    assert len(writes_log) == 4  # 2 batches * 2 objects
    for w_idx, (obj_name, pose_mat) in enumerate(writes_log):
        b_idx = w_idx // 2
        assert obj_name in ("RedCubeLeft", "BlueCubeRight")
        for ei in range(n_envs):
            ref_z = float(cases[b_idx * n_envs + ei]["objects_init_xyzw"][obj_name][2])
            assert float(pose_mat[ei, 2]) == pytest.approx(ref_z + 0.015 + float(origins_np[ei, 2]), abs=1e-6)

    ledger = res["ledger"]
    assert len(ledger) == 4
    if mode == "clean_settle":
        for row in ledger:
            assert row["evaluator_summary"]["reset_verified"] is True
            assert row["guard_failure"] is None
            assert row["steps_executed"] == 8
        assert res["accepted_count"] == 0  # Mock does not synthesize task completion physics.
    else:
        for b_idx in (0, 1):
            r0 = ledger[b_idx * 2]
            r1 = ledger[b_idx * 2 + 1]
            assert r0["evaluator_summary"]["reset_verified"] is True
            assert r0["guard_failure"] == "wave_aborted_unproven_multiworld_isolation"
            assert r0["steps_executed"] == 0
            assert r1["evaluator_summary"]["reset_verified"] is False
            assert r1["guard_failure"] == "invalid_reset"
            assert r1["steps_executed"] == 0
        assert res["accepted_count"] == 0
