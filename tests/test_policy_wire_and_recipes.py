"""PolicyWire v1 TCP loopback roundtrip, serve_policy subprocess, and recipe checks (CPU only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from bimanual_so101.core.task_contract import DEFAULT_TASK_PROMPT
from bimanual_so101.data.clean100_manifest import load_clean100_manifest
from bimanual_so101.policies.act_recipe import ACTClean100Recipe, compute_complete_episode_windows
from bimanual_so101.policies.diffusion_recipe import (
    DiffusionClean100Recipe,
    DiffusionTailSchedule,
    build_lerobot_diffusion_cli_args,
)
from bimanual_so101.policies.policy_wire import (
    CAMERA_NAMES,
    MockPolicyWireServer,
    PolicyWireClient,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_policy_wire_v1_tcp_loopback_single_and_batch() -> None:
    with MockPolicyWireServer(
        host="127.0.0.1",
        port=0,
        prediction_horizon=32,
        execution_horizon=8,
    ) as server:
        with PolicyWireClient(host=server.host, port=server.bound_port, timeout_s=5.0) as client:
            hello = client.hello()
            assert int(hello["action_width"]) == 12
            assert int(hello["prediction_horizon"]) == 32
            assert int(hello["execution_horizon"]) == 8
            assert hello["supports_batch"] is True
            assert hello["supports_noise"] is True

            client.reset(episode_id=5000, reset_epoch=1, task_prompt=DEFAULT_TASK_PROMPT)
            imgs = {cam: np.zeros((480, 480, 3), dtype=np.uint8) for cam in CAMERA_NAMES}
            q_12 = np.zeros(12, dtype=np.float32)
            obs_36 = np.zeros(36, dtype=np.float32)
            res = client.step_obs(
                episode_id=5000,
                reset_epoch=1,
                control_tick=0,
                generation_id=1,
                q_measured_12=q_12,
                obs_deployable_36d=obs_36,
                images=imgs,
                task_prompt=DEFAULT_TASK_PROMPT,
            )
            chunk = res["action_chunk"]
            assert chunk.shape == (32, 12)
            assert np.isfinite(chunk).all()

            client.reset_batch(episode_ids=[5000, 5001], reset_epochs=[1, 1], task_prompt=DEFAULT_TASK_PROMPT)
            imgs_b = {cam: np.zeros((2, 480, 480, 3), dtype=np.uint8) for cam in CAMERA_NAMES}
            q_b = np.zeros((2, 12), dtype=np.float32)
            obs_b = np.zeros((2, 36), dtype=np.float32)
            batch_res = client.step_obs_batch(
                episode_ids=[5000, 5001],
                reset_epochs=[1, 1],
                control_ticks=[0, 0],
                generation_id=2,
                q_measured_12=q_b,
                obs_deployable_36d=obs_b,
                images=imgs_b,
                task_prompt=DEFAULT_TASK_PROMPT,
            )
            chunks = batch_res["action_chunks"]
            assert chunks.shape == (2, 32, 12)
            assert np.isfinite(chunks).all()


def test_serve_policy_mock_cpu_subprocess() -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    proc = subprocess.Popen(
        [sys.executable, "scripts/serve_policy.py", "--mock-cpu", "--host", "127.0.0.1", "--port", "0"],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        assert ready_line, f"serve_policy.py exited early; stderr={proc.stderr.read() if proc.stderr else ''}"
        ready = json.loads(ready_line)
        assert ready["status"] == "READY"
        assert ready["mock_cpu"] is True
        host, port = str(ready["host"]), int(ready["port"])

        with PolicyWireClient(host=host, port=port, timeout_s=5.0) as client:
            hello = client.hello()
            assert int(hello["prediction_horizon"]) == 32
            client.reset(episode_id=5000, reset_epoch=1, task_prompt=DEFAULT_TASK_PROMPT)
            imgs = {cam: np.zeros((480, 480, 3), dtype=np.uint8) for cam in CAMERA_NAMES}
            out = client.step_obs(
                episode_id=5000,
                reset_epoch=1,
                control_tick=0,
                generation_id=1,
                q_measured_12=np.zeros(12, dtype=np.float32),
                obs_deployable_36d=np.zeros(36, dtype=np.float32),
                images=imgs,
                task_prompt=DEFAULT_TASK_PROMPT,
            )
            assert out["action_chunk"].shape == (32, 12)
            assert np.isfinite(out["action_chunk"]).all()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_act_and_diffusion_recipes_match_clean100_windows() -> None:
    m = load_clean100_manifest()
    lengths = [int(e["steps_executed"]) for e in m["episode_provenance"]]
    starts = np.cumsum([0, *lengths[:-1]]).tolist()
    ends = np.cumsum(lengths).tolist()

    act = ACTClean100Recipe()
    assert act.expected_trainable_params == 51_573_644
    assert compute_complete_episode_windows(starts, ends, drop_n_last_frames=act.drop_n_last_frames) == 79_627
    act.validate_whitelist(set(act.input_feature_shapes()), set(act.output_feature_shapes()))

    diff = DiffusionClean100Recipe()
    assert diff.expected_trainable_params == 293_052_524
    assert compute_complete_episode_windows(starts, ends, drop_n_last_frames=diff.drop_n_last_frames) == 81_827
    args = build_lerobot_diffusion_cli_args(dataset_root="datasets/clean100", output_dir="outputs/diff")
    assert "--policy.type=diffusion" in args
    assert "--policy.horizon=32" in args
    assert "--policy.n_action_steps=8" in args

    tail = DiffusionTailSchedule()
    assert tail.lr_at(16_000) == 0.0
    assert abs(tail.lr_at(16_500) - 1.2e-5) < 1e-12
    assert abs(tail.lr_at(32_000)) < 1e-15
    assert tail.lr_at(28_000) < tail.lr_at(24_000) < tail.lr_at(20_000) < tail.lr_at(16_500)
