#!/usr/bin/env python3
"""Isolated LeRobot v0.7.1 ACT & Diffusion PolicyWire v1 TCP server.

Strictly supports ONLY ``act`` and ``diffusion`` checkpoints (no VLA/WAM/RL/MCP).
Enforces the canonical 3x480x480 RGB + 12D ``observation.state`` -> 12D ``action``
contract (explicitly ignores any extra 36D state or text prompt fields).
Pass ``--mock-cpu`` for zero-GPU, zero-weight PolicyWire v1 loopback protocol tests.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.policies.policy_wire import (
    ACTION_WIDTH,
    CAMERA_NAMES,
    MockPolicyWireBackend,
    PolicyWireServer,
    derive_flow_seed,
)


class _LeRobotActDiffusionBackend:
    """Thin native LeRobot v0.7.1 backend restricted to ``act`` and ``diffusion``."""

    def __init__(
        self,
        *,
        policy_type: str,
        policy_path: Path,
        subfolder: str | None,
        execution_horizon: int,
        dtype: str,
        device: str,
        flow_seed: int | None,
        inference_micro_batch: int = 1,
    ) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.act.processor_act import make_act_pre_post_processors
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors

        if int(inference_micro_batch) != 1:
            raise ValueError("Verified production serving uses inference_micro_batch=1")

        self._torch = torch
        ckpt_dir = (policy_path / subfolder) if subfolder else policy_path
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

        cfg = PreTrainedConfig.from_pretrained(str(ckpt_dir), local_files_only=True)
        resolved_type = str(cfg.type).lower()
        if resolved_type not in ("act", "diffusion"):
            raise ValueError(f"Only 'act' and 'diffusion' are supported by this server, got {resolved_type!r}")
        if policy_type != "auto" and resolved_type != policy_type:
            raise ValueError(f"Requested --policy-type {policy_type!r}, checkpoint config is {resolved_type!r}")

        self.policy_type = resolved_type
        self.policy_path_str = str(ckpt_dir)
        self.execution_horizon = int(execution_horizon)
        self.device = str(device)
        self.dtype_str = str(dtype)
        self.dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
        self.flow_seed = flow_seed
        self.n_obs_steps = int(getattr(cfg, "n_obs_steps", 1))
        self.horizon = int(getattr(cfg, "chunk_size" if resolved_type == "act" else "horizon", 32))
        self.supports_noise = resolved_type == "diffusion"
        self.noise_shape = (1, self.horizon, ACTION_WIDTH) if self.supports_noise else None

        policy_cls = ACTPolicy if resolved_type == "act" else DiffusionPolicy
        self.policy = policy_cls.from_pretrained(str(ckpt_dir), local_files_only=True, strict=True).to(self.device).eval()

        pre_path = ckpt_dir / "policy_preprocessor.json"
        post_path = ckpt_dir / "policy_postprocessor.json"
        if pre_path.is_file() and post_path.is_file():
            from lerobot.processor import PolicyProcessorPipeline

            self.pre = PolicyProcessorPipeline.from_pretrained(str(ckpt_dir), config_filename="policy_preprocessor.json")
            self.post = PolicyProcessorPipeline.from_pretrained(str(ckpt_dir), config_filename="policy_postprocessor.json")
        else:
            maker = make_act_pre_post_processors if resolved_type == "act" else make_diffusion_pre_post_processors
            self.pre, self.post = maker(cfg, None)

        self._obs_queues: dict[tuple[int, int], deque[dict[str, Any]]] = {}

    def _vram_mib(self) -> float:
        torch = self._torch
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return round(float(torch.cuda.memory_allocated(self.device)) / (1024.0 * 1024.0), 2)
        return 0.0

    def hello_metadata(self) -> dict[str, Any]:
        return {
            "policy_type": self.policy_type,
            "policy_path": self.policy_path_str,
            "prediction_horizon": self.horizon,
            "execution_horizon": self.execution_horizon,
            "action_width": ACTION_WIDTH,
            "action_representation": "absolute_q_target",
            "relative_action_anchor": "none",
            "dtype": self.dtype_str,
            "server_vram_mib": self._vram_mib(),
            "supports_batch": True,
            "supports_noise": self.supports_noise,
            "noise_shape": [self.horizon, ACTION_WIDTH] if self.supports_noise else None,
            "supported_cameras": list(CAMERA_NAMES),
        }

    def reset(self, *, episode_id: int, reset_epoch: int, task_prompt: str) -> dict[str, Any]:
        del task_prompt  # Explicitly ignore text prompts.
        self._obs_queues[(int(episode_id), int(reset_epoch))] = deque(maxlen=self.n_obs_steps)
        return {"status": "ready"}

    def reset_batch(
        self,
        *,
        episode_ids: Sequence[int],
        reset_epochs: Sequence[int],
        task_prompt: str,
    ) -> dict[str, Any]:
        for ep_id, epoch in zip(episode_ids, reset_epochs, strict=True):
            self.reset(episode_id=int(ep_id), reset_epoch=int(epoch), task_prompt=task_prompt)
        return {"status": "ready"}

    def _pack_obs_tensors(
        self,
        *,
        key: tuple[int, int],
        q_measured_12: np.ndarray,
        images: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        torch = self._torch
        q_arr = np.asarray(q_measured_12, dtype=np.float32)
        if q_arr.ndim == 2:
            # Explicit observation sequence (T, 12) and (T, H, W, 3) supplied by caller.
            seq_len = int(q_arr.shape[0])
            start = max(0, seq_len - self.n_obs_steps)
            q_seq = q_arr[start:]
            pad = self.n_obs_steps - int(q_seq.shape[0])
            if pad > 0:
                q_seq = np.concatenate([np.repeat(q_seq[:1], pad, axis=0), q_seq], axis=0)
            packed: dict[str, Any] = {
                "observation.state": torch.from_numpy(q_seq).unsqueeze(0).to(self.device)
                if self.n_obs_steps > 1
                else torch.from_numpy(q_seq[-1]).unsqueeze(0).to(self.device)
            }
            for cam in CAMERA_NAMES:
                img_seq = np.asarray(images[cam], dtype=np.uint8)[start:]
                if pad > 0:
                    img_seq = np.concatenate([np.repeat(img_seq[:1], pad, axis=0), img_seq], axis=0)
                t_seq = torch.from_numpy(img_seq).permute(0, 3, 1, 2).float().div_(255.0)
                packed[f"observation.images.{cam}"] = (
                    t_seq.unsqueeze(0).to(self.device)
                    if self.n_obs_steps > 1
                    else t_seq[-1].unsqueeze(0).to(self.device)
                )
            return packed

        q_queue = self._obs_queues.setdefault(key, deque(maxlen=self.n_obs_steps))
        item = {
            **{
                f"observation.images.{cam}": torch.from_numpy(np.asarray(images[cam], dtype=np.uint8))
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
                for cam in CAMERA_NAMES
            },
            "observation.state": torch.from_numpy(q_arr.reshape(ACTION_WIDTH)),
        }
        if not q_queue:
            for _ in range(self.n_obs_steps):
                q_queue.append(item)
        else:
            q_queue.append(item)
        if self.n_obs_steps == 1:
            return {k: q_queue[-1][k].unsqueeze(0).to(self.device) for k in item}
        return {k: torch.stack([step[k] for step in q_queue], dim=0).unsqueeze(0).to(self.device) for k in item}

    def infer_chunk(
        self,
        *,
        episode_id: int,
        reset_epoch: int,
        control_tick: int,
        generation_id: int,
        q_measured_12: np.ndarray,
        obs_deployable_36d: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str | None,
        noise: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del generation_id, obs_deployable_36d, task_prompt  # Explicitly ignore extra 36D state and text prompt.
        torch = self._torch
        obs = self._pack_obs_tensors(
            key=(int(episode_id), int(reset_epoch)),
            q_measured_12=q_measured_12,
            images=images,
        )
        batch = self.pre(obs)
        used_noise = False
        with torch.no_grad():
            if self.supports_noise and noise is not None:
                n_arr = np.asarray(noise, dtype=np.float32)
                if n_arr.ndim == 2:
                    n_arr = n_arr[None, :, :]
                n_t = torch.from_numpy(n_arr).to(self.device)
                chunk = self.policy.predict_action_chunk(batch, noise=n_t)
                used_noise = True
            elif self.supports_noise and self.flow_seed is not None:
                case_id = f"ep_{int(episode_id)}_e{int(reset_epoch)}"
                gen = torch.Generator(device="cpu").manual_seed(
                    derive_flow_seed(self.flow_seed, case_id, 0, int(control_tick))
                )
                n_t = torch.randn(self.noise_shape, generator=gen, dtype=torch.float32).to(self.device)
                chunk = self.policy.predict_action_chunk(batch, noise=n_t)
                used_noise = True
            else:
                chunk = self.policy.predict_action_chunk(batch)
            out = self.post(chunk.float()).squeeze(0).cpu().numpy().astype(np.float32)
        return np.ascontiguousarray(out), {
            "action_representation": "absolute_q_target",
            "relative_action_anchor": "none",
            "server_vram_mib": self._vram_mib(),
            "used_noise": used_noise,
        }

    def infer_batch(
        self,
        *,
        episode_ids: Sequence[int],
        reset_epochs: Sequence[int],
        control_ticks: Sequence[int],
        generation_id: int,
        q_measured_12: np.ndarray,
        obs_deployable_36d: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str | None,
        noise: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        # Verified micro_batch=1 sequential inference inside wave batches.
        b = len(episode_ids)
        chunks: list[np.ndarray] = []
        used_noise = False
        for i in range(b):
            imgs_i = {cam: images[cam][i] for cam in CAMERA_NAMES}
            noise_i = noise[i : i + 1] if noise is not None else None
            chunk_i, meta_i = self.infer_chunk(
                episode_id=int(episode_ids[i]),
                reset_epoch=int(reset_epochs[i]),
                control_tick=int(control_ticks[i]),
                generation_id=int(generation_id),
                q_measured_12=q_measured_12[i],
                obs_deployable_36d=obs_deployable_36d[i],
                images=imgs_i,
                task_prompt=task_prompt,
                noise=noise_i,
            )
            chunks.append(chunk_i)
            used_noise = used_noise or bool(meta_i.get("used_noise", False))
        return np.ascontiguousarray(np.stack(chunks, axis=0), dtype=np.float32), {
            "action_representation": "absolute_q_target",
            "relative_action_anchor": "none",
            "server_vram_mib": self._vram_mib(),
            "used_noise": used_noise,
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy-type", choices=("auto", "diffusion", "act"), default="auto")
    p.add_argument("--policy-path", type=Path, default=None)
    p.add_argument("--subfolder", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5557)
    p.add_argument("--execution-horizon", type=int, default=8)
    p.add_argument("--inference-micro-batch", type=int, default=1)
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--flow-seed", type=int, default=0)
    p.add_argument(
        "--mock-cpu",
        action="store_true",
        help="Run zero-GPU deterministic MockPolicyWireBackend for protocol testing.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mock_cpu:
        backend: Any = MockPolicyWireBackend(
            policy_type="mock" if args.policy_type == "auto" else args.policy_type,
            prediction_horizon=32 if args.policy_type != "act" else 30,
            execution_horizon=int(args.execution_horizon),
        )
    else:
        if args.policy_path is None:
            raise SystemExit("--policy-path is required unless --mock-cpu is set.")
        backend = _LeRobotActDiffusionBackend(
            policy_type=args.policy_type,
            policy_path=args.policy_path,
            subfolder=args.subfolder,
            execution_horizon=int(args.execution_horizon),
            dtype=args.dtype,
            device=args.device,
            flow_seed=args.flow_seed,
            inference_micro_batch=int(args.inference_micro_batch),
        )

    server = PolicyWireServer(backend=backend, host=args.host, port=int(args.port))
    print(
        json.dumps(
            {"status": "READY", "host": server.host, "port": server.bound_port, "mock_cpu": bool(args.mock_cpu)}
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
