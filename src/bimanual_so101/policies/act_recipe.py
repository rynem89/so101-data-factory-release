"""Native LeRobot v0.7.1 ACT policy recipe (clean100, H30/H8, 51,573,644 params).

Explicitly whitelists 3x(3, 480, 480) RGB + 12D ``observation.state`` -> 12D ``action``.
Excludes ``observation.state_deployable_36d`` and ``action.delta_norm_12`` so no extra or
leaky features enter training or serving. Uses ``EpisodeAwareSampler(drop_n_last_frames=29)``
yielding exactly 79,627 complete H30 intra-episode windows on ``clean100``.
"""

from __future__ import annotations

import json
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
class ACTClean100Recipe:
    policy_type: str = "act"
    fps: int = 20
    n_obs_steps: int = 1
    chunk_size: int = 30
    n_action_steps: int = 8
    drop_n_last_frames: int = 29
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str = "ResNet18_Weights.IMAGENET1K_V1"
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
    kl_weight: float = 10.0
    dropout: float = 0.1
    use_imagenet_stats: bool = True
    state_norm: str = "MEAN_STD"
    action_norm: str = "MEAN_STD"
    optimizer_lr: float = 1e-5
    optimizer_lr_backbone: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    scheduler: str | None = None
    ema: bool = False
    temporal_ensemble_coeff: float | None = None
    seed: int = 1000
    video_backend: str = "pyav"
    expected_trainable_params: int = 51_573_644
    expected_complete_windows_clean100: int = 79_627  # 82,527 - 100 * 29

    def input_feature_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {k: (3, 480, 480) for k in IMAGE_FEATURE_KEYS}
        shapes[STATE_FEATURE_KEY] = (12,)
        return shapes

    def output_feature_shapes(self) -> dict[str, tuple[int, ...]]:
        return {ACTION_FEATURE_KEY: (12,)}

    def validate_whitelist(self, input_keys: set[str], output_keys: set[str]) -> None:
        exp_in = set(self.input_feature_shapes())
        exp_out = set(self.output_feature_shapes())
        if input_keys != exp_in:
            raise ValueError(f"ACT input whitelist mismatch: got {sorted(input_keys)}, expected {sorted(exp_in)}")
        if output_keys != exp_out:
            raise ValueError(f"ACT output whitelist mismatch: got {sorted(output_keys)}, expected {sorted(exp_out)}")
        for bad in FORBIDDEN_LEAK_FEATURES:
            if bad in input_keys or bad in output_keys:
                raise ValueError(f"Forbidden feature leaked into ACT whitelist: {bad!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_act_config(path: str | Path | None = None) -> dict[str, Any]:
    target = (CONFIGS_DIR / "act_clean100.json") if path is None else Path(path)
    return json.loads(target.read_text(encoding="utf-8"))


def load_act_adaptive_config(path: str | Path | None = None) -> dict[str, Any]:
    target = (CONFIGS_DIR / "act_adaptive_1792k_clean100.json") if path is None else Path(path)
    return json.loads(target.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ACTAdaptive1792kRecipe:
    """Measured ACT Adaptive v2 1.792M EMA recipe (bf16_fp32loss, 24x4=96, draw-indexed WSD)."""

    policy_type: str = "act"
    recipe_id: str = "act_adaptive_v2_d1792000_clean100"
    fps: int = 20
    n_obs_steps: int = 1
    chunk_size: int = 30
    n_action_steps: int = 8
    drop_n_last_frames: int = 29
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str = "ResNet18_Weights.IMAGENET1K_V1"
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
    kl_weight: float = 10.0
    dropout: float = 0.1
    use_imagenet_stats: bool = True
    state_norm: str = "MEAN_STD"
    action_norm: str = "MEAN_STD"
    precision: str = "bf16_fp32loss"
    kernel_mode: str = "fast_equiv"
    video_backend: str = "torchcodec"
    physical_batch_size: int = 24
    grad_accum_steps: int = 4
    effective_batch_size: int = 96
    workers: int = 8
    prefetch: int = 2
    target_draws: int = 1_792_000
    optimizer_steps: int = 18_667
    partial_final_step_draws: int = 64
    lr_scale_mode: str = "sqrt"
    lr_main_peak: float = 6.123724356957945e-05
    lr_backbone_peak: float = 1.224744871391589e-05
    optimizer_weight_decay: float = 1e-4
    warmup_draws: int = 32_000
    stable_draws: int = 1_504_000
    decay_draws: int = 512_000
    total_wsd_draws: int = 2_048_000
    min_lr_ratio: float = 0.1
    ema: bool = True
    ema_decay: float = 0.9985003750625234
    ema_update_after_step: int = 334
    ema_half_life_draws: float = 44_339.23514742401
    temporal_ensemble_coeff: float | None = None
    seed: int = 1000
    expected_trainable_params: int = 51_573_644
    expected_complete_windows_clean100: int = 79_627

    def input_feature_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {k: (3, 480, 480) for k in IMAGE_FEATURE_KEYS}
        shapes[STATE_FEATURE_KEY] = (12,)
        return shapes

    def output_feature_shapes(self) -> dict[str, tuple[int, ...]]:
        return {ACTION_FEATURE_KEY: (12,)}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_adaptive_step_count(target_draws: int, eff_batch: int) -> tuple[int, int]:
    """Return ``(optimizer_steps, final_step_draws)`` for a draw-indexed budget."""
    draws = int(target_draws)
    eb = int(eff_batch)
    if draws <= 0 or eb <= 0:
        raise ValueError(f"target_draws ({draws}) and eff_batch ({eb}) must be positive ints")
    steps = (draws + eb - 1) // eb
    rem = draws - (steps - 1) * eb
    return steps, rem


def compute_draw_indexed_wsd_lr(
    draws_seen: int,
    *,
    peak_lr: float,
    warmup_draws: int = 32_000,
    stable_draws: int = 1_504_000,
    decay_draws: int = 512_000,
    min_lr_ratio: float = 0.1,
    warmup_start_ratio: float | None = None,
) -> float:
    """Compute Warmup-Stable-Decay LR strictly as a function of cumulative sample draws.

    Matches the verified ACT Adaptive v2 ``DrawWSDScheduler``: warmup ramps linearly
    from ``warmup_start_ratio`` (defaults to ``min_lr_ratio``, i.e. ``0.1``) to ``1.0``
    at ``warmup_draws``, holds ``1.0`` through ``warmup_draws + stable_draws``, and
    cosine-decays to ``min_lr_ratio`` at ``warmup_draws + stable_draws + decay_draws``.
    """
    import math

    d = max(0, int(draws_seen))
    wu = int(warmup_draws)
    st = int(stable_draws)
    dc = int(decay_draws)
    start_r = float(min_lr_ratio if warmup_start_ratio is None else warmup_start_ratio)
    if wu < 0 or st < 0 or dc <= 0:
        raise ValueError("Invalid WSD schedule lengths")
    if peak_lr <= 0.0 or not (0.0 <= min_lr_ratio <= 1.0) or not (0.0 <= start_r <= 1.0):
        raise ValueError("Invalid peak_lr, min_lr_ratio, or warmup_start_ratio")
    if wu > 0 and d < wu:
        frac = float(d) / float(wu)
        return float(peak_lr) * (start_r + frac * (1.0 - start_r))
    stable_end = wu + st
    if d <= stable_end:
        return float(peak_lr)
    total = stable_end + dc
    if d >= total:
        return float(peak_lr) * float(min_lr_ratio)
    frac = float(d - stable_end) / float(dc)
    cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(peak_lr) * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_w)


def compute_complete_episode_windows(
    from_indices: list[int],
    to_indices: list[int],
    drop_n_last_frames: int = 29,
) -> int:
    """Compute exact number of complete intra-episode action chunks with zero padding."""
    if len(from_indices) != len(to_indices):
        raise ValueError("Mismatched episode index arrays")
    total = 0
    drop = int(drop_n_last_frames)
    for start, end in zip(from_indices, to_indices, strict=True):
        length = int(end) - int(start)
        if length > drop:
            total += length - drop
    return total


__all__ = [
    "ACTION_FEATURE_KEY",
    "ALLOWED_POLICY_INPUT_KEYS",
    "CAMERA_KEYS",
    "FORBIDDEN_LEAK_FEATURES",
    "IMAGE_FEATURE_KEYS",
    "STATE_FEATURE_KEY",
    "ACTAdaptive1792kRecipe",
    "ACTClean100Recipe",
    "compute_adaptive_step_count",
    "compute_complete_episode_windows",
    "compute_draw_indexed_wsd_lr",
    "load_act_adaptive_config",
    "load_act_config",
    "project_diffusion_config_12d_in_memory",
    "sanitize_conditioning_inputs_12d",
    "validate_policy_input_allowlist",
]
