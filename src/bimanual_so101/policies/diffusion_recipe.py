"""Native LeRobot v0.7.1 Diffusion policy recipe and low-LR cosine tail schedule.

Matches the verified ``clean100`` Diffusion runs (293,052,524 params, ResNet18 separate
encoders, SpatialSoftmax 32, H32 / exec H8 / n_obs=2, DDIM 100->10, BF16, batch 64, EMA).
Explicitly consumes strictly 3x(3, 480, 480) RGB + 12D ``observation.state`` -> 12D ``action``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import CONFIGS_DIR
from bimanual_so101.policies.policy_inputs import (
    ALLOWED_POLICY_INPUT_KEYS,
    project_diffusion_config_12d_in_memory,
    sanitize_conditioning_inputs_12d,
    validate_policy_input_allowlist,
)

CAMERA_KEYS: tuple[str, ...] = ("overview", "left_wrist", "right_wrist")
IMAGE_FEATURE_KEYS: tuple[str, ...] = tuple(f"observation.images.{k}" for k in CAMERA_KEYS)
STATE_FEATURE_KEY: str = "observation.state"
ACTION_FEATURE_KEY: str = "action"
FORBIDDEN_LEAK_FEATURES: tuple[str, ...] = ("observation.state_deployable_36d", "action.delta_norm_12")


@dataclass(frozen=True)
class DiffusionTailSchedule:
    """Verified 16K -> 32K low-LR cosine tail applied without resetting Adam/EMA/RNG."""

    schedule_id: str = "clean100_low_lr_tail_16k_32k_v1"
    start_step: int = 16_000
    end_step: int = 32_000
    warmup_steps: int = 500
    base_lr: float = 1e-4
    peak_lr: float = 1.2e-5

    def multiplier(self, step: int) -> float:
        t = int(step)
        if t <= self.start_step:
            return 0.0
        if t < self.start_step + self.warmup_steps:
            return (self.peak_lr / self.base_lr) * (t - self.start_step) / self.warmup_steps
        if t >= self.end_step:
            return 0.0
        x = (t - self.start_step - self.warmup_steps) / (self.end_step - self.start_step - self.warmup_steps)
        return (self.peak_lr / self.base_lr) * 0.5 * (1.0 + math.cos(math.pi * x))

    def lr_at(self, step: int) -> float:
        return self.base_lr * self.multiplier(step)


@dataclass(frozen=True)
class DiffusionClean100Recipe:
    policy_type: str = "diffusion"
    fps: int = 20
    n_obs_steps: int = 2
    horizon: int = 32
    n_action_steps: int = 8
    drop_n_last_frames: int = 7
    do_mask_loss_for_padding: bool = False
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str = "ResNet18_Weights.IMAGENET1K_V1"
    use_group_norm: bool = False
    use_separate_rgb_encoder_per_camera: bool = True
    spatial_softmax_num_keypoints: int = 32
    resize_shape: tuple[int, int] = (256, 256)
    crop_ratio: float = 1.0
    crop_shape: tuple[int, int] | None = None
    crop_is_random: bool = True
    down_dims: tuple[int, int, int] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    noise_scheduler_type: str = "DDIM"
    num_train_timesteps: int = 100
    num_inference_steps: int = 10
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 1e-4
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    use_imagenet_stats: bool = True
    state_norm: str = "MIN_MAX"
    action_norm: str = "MIN_MAX"
    batch_size: int = 64
    lr: float = 1e-4
    betas: tuple[float, float] = (0.95, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-6
    grad_clip_norm: float = 10.0
    warmup_steps: int = 500
    ema_inv_gamma: float = 1.0
    ema_power: float = 0.75
    ema_min_decay: float = 0.0
    ema_max_decay: float = 0.9999
    use_bf16: bool = True
    seed: int = 1000
    video_backend: str = "pyav"
    image_transforms_enable: bool = False
    expected_trainable_params: int = 293_052_524
    expected_complete_windows_clean100: int = 81_827  # 82,527 - 100 * 7
    tail_schedule: DiffusionTailSchedule = DiffusionTailSchedule()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_diffusion_config(path: str | Path | None = None) -> dict[str, Any]:
    target = (CONFIGS_DIR / "diffusion_clean100.json") if path is None else Path(path)
    return json.loads(target.read_text(encoding="utf-8"))


def build_lerobot_diffusion_cli_args(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    steps: int = 12_500,
    batch_size: int = 64,
    num_workers: int = 6,
    save_freq: int = 2_500,
    seed: int = 1000,
    resume_config_path: str | Path | None = None,
    recipe: DiffusionClean100Recipe | None = None,
) -> list[str]:
    """Build native ``lerobot-train`` CLI arguments for clean100 Diffusion."""
    r = DiffusionClean100Recipe() if recipe is None else recipe
    if resume_config_path is not None:
        return [
            f"--config_path={Path(resume_config_path)}",
            "--resume=true",
            f"--steps={int(steps)}",
            f"--save_freq={int(save_freq)}",
            f"--num_workers={int(num_workers)}",
            "--prefetch_factor=1",
            "--persistent_workers=true",
            f"--dataset.video_backend={r.video_backend}",
            f"--output_dir={Path(output_dir)}",
        ]
    return [
        "--policy.type=diffusion",
        "--policy.push_to_hub=false",
        "--policy.device=cuda",
        f"--policy.n_obs_steps={r.n_obs_steps}",
        f"--policy.horizon={r.horizon}",
        f"--policy.n_action_steps={r.n_action_steps}",
        f"--policy.drop_n_last_frames={r.drop_n_last_frames}",
        f"--policy.do_mask_loss_for_padding={str(r.do_mask_loss_for_padding).lower()}",
        f"--policy.vision_backbone={r.vision_backbone}",
        f"--policy.pretrained_backbone_weights={r.pretrained_backbone_weights}",
        f"--policy.use_group_norm={str(r.use_group_norm).lower()}",
        f"--policy.use_separate_rgb_encoder_per_camera={str(r.use_separate_rgb_encoder_per_camera).lower()}",
        f"--policy.spatial_softmax_num_keypoints={r.spatial_softmax_num_keypoints}",
        f"--policy.resize_shape=[{r.resize_shape[0]},{r.resize_shape[1]}]",
        f"--policy.crop_ratio={r.crop_ratio}",
        "--policy.crop_shape=null",
        f"--policy.down_dims=[{','.join(str(d) for d in r.down_dims)}]",
        f"--policy.noise_scheduler_type={r.noise_scheduler_type}",
        f"--policy.num_train_timesteps={r.num_train_timesteps}",
        f"--policy.num_inference_steps={r.num_inference_steps}",
        "--dataset.repo_id=local/clean100",
        f"--dataset.root={Path(dataset_root)}",
        f"--dataset.video_backend={r.video_backend}",
        f"--dataset.use_imagenet_stats={str(r.use_imagenet_stats).lower()}",
        f"--dataset.image_transforms.enable={str(r.image_transforms_enable).lower()}",
        f"--output_dir={Path(output_dir)}",
        f"--steps={int(steps)}",
        f"--batch_size={int(batch_size)}",
        f"--num_workers={int(num_workers)}",
        "--prefetch_factor=1",
        "--persistent_workers=true",
        f"--save_freq={int(save_freq)}",
        f"--seed={int(seed)}",
        "--wandb.enable=false",
        "--eval_freq=0",
        "--policy.use_amp=false",
        f"--optimizer.lr={r.lr}",
        f"--optimizer.weight_decay={r.weight_decay}",
        f"--optimizer.grad_clip_norm={r.grad_clip_norm}",
        f"--scheduler.num_warmup_steps={r.warmup_steps}",
        "--ema.enable=true",
        f"--ema.inv_gamma={r.ema_inv_gamma}",
        f"--ema.power={r.ema_power}",
        f"--ema.min_decay={r.ema_min_decay}",
        f"--ema.max_decay={r.ema_max_decay}",
    ]


__all__ = [
    "ACTION_FEATURE_KEY",
    "ALLOWED_POLICY_INPUT_KEYS",
    "CAMERA_KEYS",
    "FORBIDDEN_LEAK_FEATURES",
    "IMAGE_FEATURE_KEYS",
    "STATE_FEATURE_KEY",
    "DiffusionClean100Recipe",
    "DiffusionTailSchedule",
    "build_lerobot_diffusion_cli_args",
    "load_diffusion_config",
    "project_diffusion_config_12d_in_memory",
    "sanitize_conditioning_inputs_12d",
    "validate_policy_input_allowlist",
]
