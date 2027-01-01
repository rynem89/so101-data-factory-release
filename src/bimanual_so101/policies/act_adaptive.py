"""Portable ACT Adaptive v2 (E96, 1,792,000 draws / 18,667 updates) training & selection.

Pure-Python/NumPy scheduling, step planning, checkpoint/resume verification, and
``dev4``/``dev8``/``dev12`` ``locked40`` selection binding run strictly on CPU with zero
top-level ``torch`` or ``lerobot`` imports. GPU runtime functions lazily import
``torch`` and ``lerobot`` only inside worker execution.

Zero hardcoded private paths, zero sibling-repo imports, and zero external ``reserved20``
dependency so clean-checkout users with ``clean100`` alone can train and select end-to-end.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.policies.act_milestone import (
    ACT_EXPECTED_ADAM_PARAM_STATES,
    CLEAN100_FILE_COUNT,
    CLEAN100_H30_WINDOW_COUNT,
    build_deterministic_sample_order,
    capture_rng,
    digest_rng,
    ids_digest,
    restore_rng,
    rng_probe,
    save_json_exclusive,
    sha256_file,
    verify_act_optimizer_state,
    verify_clean100_dataset_and_backbone,
)
from bimanual_so101.policies.act_recipe import (
    ACTION_FEATURE_KEY,
    FORBIDDEN_LEAK_FEATURES,
    IMAGE_FEATURE_KEYS,
    STATE_FEATURE_KEY,
    ACTAdaptive1792kRecipe,
)
from bimanual_so101.policies.policy_inputs import (
    sanitize_conditioning_inputs_12d,
    validate_policy_input_allowlist,
)
from bimanual_so101.sim.gpu_guard import DEFAULT_MAX_TOTAL_VRAM_MIB

ACT_ADAPTIVE_FPS: int = 20
ACT_ADAPTIVE_CHUNK_SIZE: int = 30
ACT_ADAPTIVE_EXEC_HORIZON: int = 8
ACT_ADAPTIVE_DROP_N_LAST_FRAMES: int = 29
ACT_ADAPTIVE_REF_EFF_BATCH: int = 64
ACT_ADAPTIVE_REF_LR_MAIN: float = 5e-5
ACT_ADAPTIVE_REF_LR_BACKBONE: float = 1e-5
ACT_ADAPTIVE_WEIGHT_DECAY: float = 1e-4
ACT_ADAPTIVE_GRAD_CLIP_NORM: float = 10.0
ACT_ADAPTIVE_REF_EMA_DECAY: float = 0.999
ACT_ADAPTIVE_EMA_HALF_LIFE_DRAWS: float = (
    float(ACT_ADAPTIVE_REF_EFF_BATCH) * math.log(0.5) / math.log(ACT_ADAPTIVE_REF_EMA_DECAY)
)
ACT_ADAPTIVE_TARGET_DRAWS_DEFAULT: int = 1_792_000
ACT_ADAPTIVE_WSD_BASE_WARMUP_DRAWS: int = 32_000
ACT_ADAPTIVE_WSD_MIN_WARMUP_UPDATES: int = 100
ACT_ADAPTIVE_WSD_DECAY_START_DRAWS: int = 1_536_000
ACT_ADAPTIVE_WSD_DECAY_DRAWS: int = 512_000
ACT_ADAPTIVE_WSD_TOTAL_DRAWS: int = 2_048_000
ACT_ADAPTIVE_WSD_MIN_LR_RATIO: float = 0.1
ACT_ADAPTIVE_NATIVE_PARAM_COUNT: int = 51_573_644
ACT_ADAPTIVE_VIDEO_DECODER_CACHE_SIZE: int = 16
ACT_ADAPTIVE_IDLE_VRAM_MAX_MIB: float = 4096.0
ACT_ADAPTIVE_PAD_KEY: str = "action_is_pad"
ACT_ADAPTIVE_WHITELIST_KEYS: tuple[str, ...] = (
    *IMAGE_FEATURE_KEYS,
    STATE_FEATURE_KEY,
    ACTION_FEATURE_KEY,
    ACT_ADAPTIVE_PAD_KEY,
)

ACT_ADAPTIVE_MILESTONE_DRAWS: tuple[int, ...] = (
    64_000,
    128_000,
    256_000,
    512_000,
    768_000,
    1_024_000,
    1_280_000,
    1_536_000,
    1_792_000,
    2_048_000,
)
ACT_ADAPTIVE_VALID_PHYS_BATCHES: tuple[int, ...] = (8, 16, 24, 32, 40, 48, 64)
ACT_ADAPTIVE_VALID_EFF_BATCHES: tuple[int, ...] = (
    64,
    80,
    96,
    128,
    160,
    192,
    256,
    320,
    384,
    512,
    1024,
)
ACT_ADAPTIVE_VALID_PRECISIONS: tuple[str, ...] = ("bf16_fp32loss", "fp32_tf32")
ACT_ADAPTIVE_VALID_KERNEL_MODES: tuple[str, ...] = ("eager", "fast_equiv")
ACT_ADAPTIVE_VALID_VIDEO_BACKENDS: tuple[str, ...] = ("torchcodec", "pyav")
ACT_ADAPTIVE_VALID_LR_SCALE_MODES: tuple[str, ...] = ("sqrt", "linear", "none")
ACT_ADAPTIVE_DEV8_SEEDS: tuple[int, ...] = (
    961100,
    961101,
    961102,
    961103,
    961000,
    961001,
    961002,
    961003,
)

ACT_ADAPTIVE_PRETRAINED_FILES: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)
ACT_ADAPTIVE_CHECKPOINT_FILES: frozenset[str] = frozenset(
    {f"pretrained_model/{n}" for n in ACT_ADAPTIVE_PRETRAINED_FILES}
    | {f"pretrained_model_ema/{n}" for n in ACT_ADAPTIVE_PRETRAINED_FILES}
    | {"training_state.pt", "rng_state.pt"}
)

SCHEMA_ACT_ADAPTIVE_CHECKPOINT: str = "act_adaptive_v2_checkpoint_v1"
SCHEMA_ACT_ADAPTIVE_PHASE: str = "act_adaptive_v2_train_phase_v1"
SCHEMA_ACT_ADAPTIVE_SELECTION: str = "act_adaptive_v2_locked40_selection_v1"

ACT_ADAPTIVE_RANKING_RULE: str = (
    "RW1650 with retreat, strict1050, RW basket-only-inclusive, "
    "RW basket/handover/lift/pickup, strict placement/handover/lift/pickup, "
    "fewer guards, earlier draws, earlier step, raw before ema on exact tie"
)


def _req(cond: Any, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def ema_decay_for_draws(n_draws: int | float) -> float:
    """Exposure-invariant EMA decay matched to ``REF_EMA_DECAY=0.999`` at ``E=64``."""
    d = float(n_draws)
    _req(d > 0.0, f"n_draws must be > 0, got {n_draws}")
    return float(ACT_ADAPTIVE_REF_EMA_DECAY ** (d / float(ACT_ADAPTIVE_REF_EFF_BATCH)))


def wsd_multiplier_at_draws(
    draws: int,
    warmup_draws: int,
    stable_draws: int,
    decay_draws: int,
    min_lr_ratio: float = ACT_ADAPTIVE_WSD_MIN_LR_RATIO,
) -> float:
    """Draw-indexed Warmup-Stable-Decay multiplier (warmup ramps from ``min_lr_ratio`` to ``1.0``)."""
    d = int(draws)
    wu = int(warmup_draws)
    st = int(stable_draws)
    dc = int(decay_draws)
    mr = float(min_lr_ratio)
    _req(wu >= 0 and st >= 0 and dc > 0, "Invalid WSD phase lengths")
    _req(0.0 <= mr <= 1.0, f"Invalid min_lr_ratio: {mr}")
    decay_start = wu + st
    total = decay_start + dc
    if wu > 0 and d < wu:
        factor = d / float(wu)
    elif d < decay_start:
        return 1.0
    elif d < total:
        prog = (d - decay_start) / float(dc)
        factor = 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        return mr
    return max(0.0, factor * (1.0 - mr) + mr)


def compute_adaptive_hyperparams(
    eff_batch: int,
    *,
    lr_scale_mode: str = "sqrt",
    target_draws: int = ACT_ADAPTIVE_TARGET_DRAWS_DEFAULT,
) -> dict[str, Any]:
    """Compute exposure-matched LR, WSD draw milestones, EMA decay, and step counts."""
    eb = int(eff_batch)
    td = int(target_draws)
    _req(eb in ACT_ADAPTIVE_VALID_EFF_BATCHES, f"Unsupported eff_batch={eb}; allowed={ACT_ADAPTIVE_VALID_EFF_BATCHES}")
    _req(lr_scale_mode in ACT_ADAPTIVE_VALID_LR_SCALE_MODES, f"Unsupported lr_scale_mode={lr_scale_mode!r}")
    _req(1 <= td <= ACT_ADAPTIVE_WSD_TOTAL_DRAWS, f"target_draws out of range: {td}")

    ratio = float(eb) / float(ACT_ADAPTIVE_REF_EFF_BATCH)
    if lr_scale_mode == "sqrt":
        lr_scale = math.sqrt(ratio)
    elif lr_scale_mode == "linear":
        lr_scale = ratio
    else:
        lr_scale = 1.0

    lr_main = ACT_ADAPTIVE_REF_LR_MAIN * lr_scale
    lr_backbone = ACT_ADAPTIVE_REF_LR_BACKBONE * lr_scale
    warmup_draws = max(ACT_ADAPTIVE_WSD_BASE_WARMUP_DRAWS, ACT_ADAPTIVE_WSD_MIN_WARMUP_UPDATES * eb)
    decay_start_draws = ACT_ADAPTIVE_WSD_DECAY_START_DRAWS
    _req(warmup_draws < decay_start_draws, f"warmup_draws={warmup_draws} must be < decay_start={decay_start_draws}")
    stable_draws = decay_start_draws - warmup_draws
    decay_draws = ACT_ADAPTIVE_WSD_DECAY_DRAWS
    total_wsd_draws = decay_start_draws + decay_draws

    ema_decay = ema_decay_for_draws(eb)
    ema_update_after_step = math.ceil(float(warmup_draws) / float(eb))
    full_updates = td // eb
    final_short_draws = td % eb
    total_updates = full_updates + (1 if final_short_draws > 0 else 0)

    sample_pts = sorted({0, warmup_draws, 64_000, decay_start_draws, ACT_ADAPTIVE_TARGET_DRAWS_DEFAULT, total_wsd_draws})
    wsd_samples = {}
    for pt in sample_pts:
        mult = wsd_multiplier_at_draws(pt, warmup_draws, stable_draws, decay_draws, ACT_ADAPTIVE_WSD_MIN_LR_RATIO)
        wsd_samples[str(pt)] = {
            "multiplier": mult,
            "lr_main": lr_main * mult,
            "lr_backbone": lr_backbone * mult,
        }

    return {
        "eff_batch": eb,
        "ref_eff_batch": ACT_ADAPTIVE_REF_EFF_BATCH,
        "lr_scale_mode": lr_scale_mode,
        "lr_scale_factor": lr_scale,
        "lr_main": lr_main,
        "lr_backbone": lr_backbone,
        "weight_decay": ACT_ADAPTIVE_WEIGHT_DECAY,
        "grad_clip_norm": ACT_ADAPTIVE_GRAD_CLIP_NORM,
        "warmup_draws": warmup_draws,
        "stable_draws": stable_draws,
        "decay_start_draws": decay_start_draws,
        "decay_draws": decay_draws,
        "total_wsd_draws": total_wsd_draws,
        "min_lr_ratio": ACT_ADAPTIVE_WSD_MIN_LR_RATIO,
        "ema_decay": ema_decay,
        "ema_update_after_step": ema_update_after_step,
        "ema_half_life_draws": ACT_ADAPTIVE_EMA_HALF_LIFE_DRAWS,
        "target_draws": td,
        "full_updates": full_updates,
        "final_short_draws": final_short_draws,
        "total_updates": total_updates,
        "wsd_samples": wsd_samples,
    }


class DrawWSDScheduler:
    """Deterministic draw-indexed Warmup-Stable-Decay LR scheduler (``weights_only=True`` state)."""

    def __init__(
        self,
        optimizer: Any,
        *,
        warmup_draws: int,
        stable_draws: int,
        decay_draws: int,
        min_lr_ratio: float = ACT_ADAPTIVE_WSD_MIN_LR_RATIO,
    ) -> None:
        _req(warmup_draws > 0 and stable_draws >= 0 and decay_draws > 0, "Invalid WSD draw phase lengths")
        self.optimizer = optimizer
        self.base_lrs: list[float] = [float(g["lr"]) for g in optimizer.param_groups]
        self.warmup_draws = int(warmup_draws)
        self.stable_draws = int(stable_draws)
        self.decay_draws = int(decay_draws)
        self.min_lr_ratio = float(min_lr_ratio)
        self.draws_completed = 0
        self.num_updates = 0
        self.apply_current_lr()

    @property
    def last_multiplier(self) -> float:
        return wsd_multiplier_at_draws(
            self.draws_completed,
            self.warmup_draws,
            self.stable_draws,
            self.decay_draws,
            self.min_lr_ratio,
        )

    def apply_current_lr(self) -> list[float]:
        mult = self.last_multiplier
        lrs: list[float] = []
        for g, base in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            lr = base * mult
            g["lr"] = lr
            lrs.append(lr)
        return lrs

    def step(self, step_draws: int) -> list[float]:
        sd = int(step_draws)
        _req(sd > 0, f"step_draws must be > 0, got {sd}")
        self.draws_completed += sd
        self.num_updates += 1
        return self.apply_current_lr()

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lrs": [float(x) for x in self.base_lrs],
            "warmup_draws": int(self.warmup_draws),
            "stable_draws": int(self.stable_draws),
            "decay_draws": int(self.decay_draws),
            "min_lr_ratio": float(self.min_lr_ratio),
            "draws_completed": int(self.draws_completed),
            "num_updates": int(self.num_updates),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        _req(int(state["warmup_draws"]) == self.warmup_draws, "Scheduler warmup_draws mismatch")
        _req(int(state["stable_draws"]) == self.stable_draws, "Scheduler stable_draws mismatch")
        _req(int(state["decay_draws"]) == self.decay_draws, "Scheduler decay_draws mismatch")
        _req(abs(float(state["min_lr_ratio"]) - self.min_lr_ratio) < 1e-12, "Scheduler min_lr_ratio mismatch")
        loaded_bases = [float(x) for x in state["base_lrs"]]
        _req(len(loaded_bases) == len(self.base_lrs), "Scheduler param group count mismatch")
        _req(
            all(abs(a - b) < 1e-12 for a, b in zip(loaded_bases, self.base_lrs, strict=True)),
            "Scheduler base_lrs mismatch",
        )
        self.draws_completed = int(state["draws_completed"])
        self.num_updates = int(state["num_updates"])
        self.apply_current_lr()


def plan_training_steps(
    start_draws: int,
    target_draws: int,
    phys_batch: int,
    eff_batch: int,
    *,
    start_step: int = 0,
) -> list[dict[str, Any]]:
    """Plan exact variable-size microbatch steps (handles short final step, e.g. ``[24, 24, 16]``)."""
    s_d = int(start_draws)
    t_d = int(target_draws)
    pb = int(phys_batch)
    eb = int(eff_batch)
    _req(0 <= s_d < t_d <= ACT_ADAPTIVE_WSD_TOTAL_DRAWS, f"Invalid start_draws/target_draws: {s_d} -> {t_d}")
    _req(pb in ACT_ADAPTIVE_VALID_PHYS_BATCHES, f"Invalid phys_batch: {pb}")
    _req(eb in ACT_ADAPTIVE_VALID_EFF_BATCHES, f"Invalid eff_batch: {eb}")
    _req(eb % pb == 0, f"eff_batch={eb} must be divisible by phys_batch={pb}")
    _req(int(start_step) >= 0, f"Invalid start_step: {start_step}")

    steps: list[dict[str, Any]] = []
    cur = s_d
    u = int(start_step)
    while cur < t_d:
        u += 1
        step_draws = min(eb, t_d - cur)
        n_full = step_draws // pb
        rem = step_draws % pb
        micro_sizes = [pb] * n_full + ([rem] if rem > 0 else [])
        _req(sum(micro_sizes) == step_draws and all(0 < m <= pb for m in micro_sizes), "Bad micro_sizes plan")
        steps.append(
            {
                "step": u,
                "draws_before": cur,
                "draws_after": cur + step_draws,
                "step_draws": step_draws,
                "micro_sizes": micro_sizes,
                "is_short_final": bool(step_draws < eb),
            }
        )
        cur += step_draws
    _req(steps and steps[-1]["draws_after"] == t_d, "Step plan did not hit target_draws exactly")
    return steps


def resolve_milestone_plan(
    steps: Sequence[Mapping[str, Any]],
    milestone_draws: Sequence[int] | None,
    start_draws: int,
    target_draws: int,
) -> tuple[dict[int, list[int]], list[dict[str, Any]]]:
    """Map target draw milestones onto exact optimizer update steps."""
    _req(bool(steps), "Empty step plan")
    if milestone_draws:
        ms = sorted({int(m) for m in milestone_draws})
    else:
        ms = [int(m) for m in ACT_ADAPTIVE_MILESTONE_DRAWS if int(start_draws) < int(m) <= int(target_draws)]
    if int(target_draws) not in ms:
        ms.append(int(target_draws))
    ms = sorted(set(ms))
    _req(
        all(int(start_draws) < m <= int(target_draws) for m in ms),
        f"Milestones out of ({start_draws}, {target_draws}]: {ms}",
    )

    milestone_map: dict[int, list[int]] = {}
    schedule: list[dict[str, Any]] = []
    idx = 0
    for target_m in ms:
        while idx < len(steps) and int(steps[idx]["draws_after"]) < target_m:
            idx += 1
        _req(idx < len(steps), f"No step reaches milestone_draw={target_m}")
        st = steps[idx]
        milestone_map.setdefault(int(st["step"]), []).append(int(target_m))
        schedule.append(
            {
                "target_draw": int(target_m),
                "step": int(st["step"]),
                "draws_after": int(st["draws_after"]),
                "draw_overshoot": int(st["draws_after"]) - int(target_m),
            }
        )
    _req(
        int(steps[-1]["step"]) in milestone_map and int(steps[-1]["draws_after"]) == int(target_draws),
        "Final target draw milestone missing",
    )
    return milestone_map, schedule


# ---------------------------------------------------------------------------
# Fast exact-objective ACT forward & fail-closed FP32 KL/L1 loss
# ---------------------------------------------------------------------------
def apply_kernel_mode(policy: Any, kernel_mode: str) -> None:
    """Apply ``eager`` or ``fast_equiv`` (channels_last backbone + input projection)."""
    import torch

    _req(kernel_mode in ACT_ADAPTIVE_VALID_KERNEL_MODES, f"Unsupported kernel_mode={kernel_mode!r}")
    if kernel_mode == "fast_equiv":
        policy.model.backbone.to(memory_format=torch.channels_last)
        policy.model.encoder_img_feat_input_proj.to(memory_format=torch.channels_last)


def _run_act_encoder_layer_sdpa(layer: Any, x: Any, pos_embed: Any = None, key_padding_mask: Any = None) -> Any:
    skip = x
    if layer.pre_norm:
        x = layer.norm1(x)
    q = k = x if pos_embed is None else x + pos_embed
    x = layer.self_attn(q, k, value=x, key_padding_mask=key_padding_mask, need_weights=False)[0]
    x = skip + layer.dropout1(x)
    if layer.pre_norm:
        skip = x
        x = layer.norm2(x)
    else:
        x = layer.norm1(x)
        skip = x
    x = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
    x = skip + layer.dropout2(x)
    if not layer.pre_norm:
        x = layer.norm2(x)
    return x


def _run_act_decoder_layer_sdpa(
    layer: Any,
    x: Any,
    encoder_out: Any,
    decoder_pos_embed: Any = None,
    encoder_pos_embed: Any = None,
) -> Any:
    skip = x
    if layer.pre_norm:
        x = layer.norm1(x)
    q = k = layer.maybe_add_pos_embed(x, decoder_pos_embed)
    x = layer.self_attn(q, k, value=x, need_weights=False)[0]
    x = skip + layer.dropout1(x)
    if layer.pre_norm:
        skip = x
        x = layer.norm2(x)
    else:
        x = layer.norm1(x)
        skip = x
    x = layer.multihead_attn(
        query=layer.maybe_add_pos_embed(x, decoder_pos_embed),
        key=layer.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
        value=encoder_out,
        need_weights=False,
    )[0]
    x = skip + layer.dropout2(x)
    if layer.pre_norm:
        skip = x
        x = layer.norm3(x)
    else:
        x = layer.norm2(x)
        skip = x
    x = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
    x = skip + layer.dropout3(x)
    if not layer.pre_norm:
        x = layer.norm3(x)
    return x


def fast_act_model_forward(
    act_model: Any,
    model_batch: Mapping[str, Any],
    *,
    unpadded_hint: bool = False,
) -> tuple[Any, tuple[Any, Any]]:
    """Mathematically equivalent ACT forward using channels_last 3-cam cat & SDPA."""
    import torch
    from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

    if act_model.config.use_vae and act_model.training:
        _req(ACTION in model_batch, "actions must be provided when using the variational objective in training mode.")

    batch_size = (
        int(model_batch[OBS_IMAGES][0].shape[0])
        if OBS_IMAGES in model_batch
        else int(model_batch[OBS_ENV_STATE].shape[0])
    )
    if act_model.config.use_vae and ACTION in model_batch and act_model.training:
        cls_embed = act_model.vae_encoder_cls_embed.weight.unsqueeze(0).expand(batch_size, 1, -1)
        if act_model.config.robot_state_feature:
            robot_state_embed = act_model.vae_encoder_robot_state_input_proj(model_batch[OBS_STATE]).unsqueeze(1)
            action_embed = act_model.vae_encoder_action_input_proj(model_batch[ACTION])
            vae_encoder_input = torch.cat([cls_embed, robot_state_embed, action_embed], dim=1)
        else:
            action_embed = act_model.vae_encoder_action_input_proj(model_batch[ACTION])
            vae_encoder_input = torch.cat([cls_embed, action_embed], dim=1)
        pos_vae = act_model.vae_encoder_pos_enc.detach().permute(1, 0, 2)
        if unpadded_hint:
            key_padding_mask = None
        else:
            cls_joint_is_pad = torch.full(
                (batch_size, 2 if act_model.config.robot_state_feature else 1),
                False,
                dtype=torch.bool,
                device=model_batch[OBS_STATE].device,
            )
            key_padding_mask = torch.cat([cls_joint_is_pad, model_batch[ACT_ADAPTIVE_PAD_KEY]], dim=1)
        vx = vae_encoder_input.permute(1, 0, 2)
        for layer in act_model.vae_encoder.layers:
            vx = _run_act_encoder_layer_sdpa(layer, vx, pos_embed=pos_vae, key_padding_mask=key_padding_mask)
        vx = act_model.vae_encoder.norm(vx)
        latent_pdf_params = act_model.vae_encoder_latent_output_proj(vx[0])
        mu = latent_pdf_params[:, : act_model.config.latent_dim]
        log_sigma_x2 = latent_pdf_params[:, act_model.config.latent_dim :]
        latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
    else:
        mu = log_sigma_x2 = None
        latent_sample = torch.zeros(
            [batch_size, act_model.config.latent_dim],
            dtype=act_model.encoder_latent_input_proj.weight.dtype,
            device=model_batch[OBS_STATE].device,
        )

    tok_parts = [act_model.encoder_latent_input_proj(latent_sample).unsqueeze(0)]
    pos_parts = [act_model.encoder_1d_feature_pos_embed.weight.unsqueeze(1)]
    if act_model.config.robot_state_feature:
        tok_parts.append(act_model.encoder_robot_state_input_proj(model_batch[OBS_STATE]).unsqueeze(0))
    if act_model.config.env_state_feature:
        tok_parts.append(act_model.encoder_env_state_input_proj(model_batch[OBS_ENV_STATE]).unsqueeze(0))

    if act_model.config.image_features:
        imgs = model_batch[OBS_IMAGES]
        n_cams = len(imgs)
        imgs_cat = torch.cat(imgs, dim=0).contiguous(memory_format=torch.channels_last)
        feats = act_model.backbone(imgs_cat)["feature_map"]
        cam_pos_single = act_model.encoder_cam_feat_pos_embed(feats[:1]).to(dtype=feats.dtype)
        feats = act_model.encoder_img_feat_input_proj(feats)
        _, channels, height, width = feats.shape
        hw = height * width
        cam_tokens = (
            feats.contiguous()
            .view(n_cams, batch_size, channels, hw)
            .permute(0, 3, 1, 2)
            .reshape(n_cams * hw, batch_size, channels)
        )
        cam_pos = cam_pos_single.contiguous().view(1, channels, hw).permute(2, 0, 1).repeat(n_cams, 1, 1)
        tok_parts.append(cam_tokens)
        pos_parts.append(cam_pos)

    encoder_in_tokens = torch.cat(tok_parts, dim=0)
    encoder_in_pos_embed = torch.cat(pos_parts, dim=0)
    ex = encoder_in_tokens
    for layer in act_model.encoder.layers:
        ex = _run_act_encoder_layer_sdpa(layer, ex, pos_embed=encoder_in_pos_embed, key_padding_mask=None)
    encoder_out = act_model.encoder.norm(ex)

    decoder_in = torch.zeros(
        (act_model.config.chunk_size, batch_size, act_model.config.dim_model),
        dtype=encoder_in_pos_embed.dtype,
        device=encoder_in_pos_embed.device,
    )
    dec_pos = act_model.decoder_pos_embed.weight.unsqueeze(1)
    dx = decoder_in
    for layer in act_model.decoder.layers:
        dx = _run_act_decoder_layer_sdpa(
            layer,
            dx,
            encoder_out,
            decoder_pos_embed=dec_pos,
            encoder_pos_embed=encoder_in_pos_embed,
        )
    decoder_out = act_model.decoder.norm(dx)
    actions = act_model.action_head(decoder_out.transpose(0, 1))
    return actions, (mu, log_sigma_x2)


def compute_fp32_act_loss_terms(
    actions_hat: Any,
    target_actions: Any,
    action_is_pad: Any,
    mu_hat: Any,
    log_sigma_x2_hat: Any,
    kl_weight: float,
) -> tuple[Any, float, float]:
    """Exact FP32 masked L1 + KL divergence (rejects BF16 negative-KL cancellation)."""
    import torch.nn.functional as F  # noqa: N812

    actions_f32 = actions_hat.float()
    target_f32 = target_actions.float()
    abs_err = F.l1_loss(target_f32, actions_f32, reduction="none")
    valid_mask = (~action_is_pad).unsqueeze(-1)
    num_valid = valid_mask.sum() * abs_err.shape[-1]
    l1_loss = (abs_err * valid_mask).sum() / num_valid.clamp_min(1)

    l1_val = float(l1_loss.detach().item())
    _req(np.isfinite(l1_val) and l1_val >= 0.0, f"Invalid l1_loss: {l1_val}")

    if mu_hat is not None and log_sigma_x2_hat is not None:
        mu_f32 = mu_hat.float()
        log_sigma_f32 = log_sigma_x2_hat.float()
        mean_kld = (-0.5 * (1.0 + log_sigma_f32 - mu_f32.pow(2) - log_sigma_f32.exp())).sum(-1).mean()
        kld_val = float(mean_kld.detach().item())
        _req(np.isfinite(kld_val), f"Non-finite kld_loss: {kld_val}")
        _req(kld_val >= -1e-6, f"Negative kld_loss detected ({kld_val:.8f}); possible BF16 cancellation!")
        loss = l1_loss + mean_kld * float(kl_weight)
    else:
        kld_val = 0.0
        loss = l1_loss

    loss_val = float(loss.detach().item())
    _req(np.isfinite(loss_val), f"Non-finite total loss: {loss_val}")
    return loss, l1_val, kld_val


def compute_act_loss_safe(
    policy: Any,
    batch: Mapping[str, Any],
    precision: str,
    *,
    kernel_mode: str = "fast_equiv",
    unpadded_hint: bool = False,
) -> tuple[Any, dict[str, float]]:
    """Compute ACT loss under ``(eager|fast_equiv) x (fp32_tf32|bf16_fp32loss)``."""
    import torch
    from lerobot.utils.constants import OBS_IMAGES

    _req(precision in ACT_ADAPTIVE_VALID_PRECISIONS, f"Unsupported precision={precision!r}")
    _req(kernel_mode in ACT_ADAPTIVE_VALID_KERNEL_MODES, f"Unsupported kernel_mode={kernel_mode!r}")

    if precision == "fp32_tf32" and kernel_mode == "eager":
        loss, logs = policy(batch)
        l1_val = float(logs["l1_loss"])
        kld_val = float(logs.get("kld_loss", 0.0))
        loss_val = float(loss.detach().item())
        _req(
            np.isfinite(loss_val) and np.isfinite(l1_val) and np.isfinite(kld_val),
            f"Non-finite loss/logs: {loss_val} {logs}",
        )
        _req(l1_val >= 0.0 and kld_val >= -1e-6, f"Invalid loss terms: l1={l1_val}, kld={kld_val}")
        return loss, {"loss": loss_val, "l1_loss": l1_val, "kld_loss": kld_val}

    dev_type = "cuda" if batch[STATE_FEATURE_KEY].device.type == "cuda" else "cpu"
    model_batch = dict(batch)
    if policy.config.image_features:
        model_batch[OBS_IMAGES] = [model_batch[k] for k in policy.config.image_features]

    def _run_model() -> tuple[Any, tuple[Any, Any]]:
        if kernel_mode == "fast_equiv":
            return fast_act_model_forward(policy.model, model_batch, unpadded_hint=unpadded_hint)
        return policy.model(model_batch)

    if precision == "bf16_fp32loss":
        with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
            actions_hat, (mu_hat, log_sigma_x2_hat) = _run_model()
        with torch.autocast(device_type=dev_type, enabled=False):
            loss, l1_val, kld_val = compute_fp32_act_loss_terms(
                actions_hat,
                batch[ACTION_FEATURE_KEY],
                batch[ACT_ADAPTIVE_PAD_KEY],
                mu_hat if policy.config.use_vae else None,
                log_sigma_x2_hat if policy.config.use_vae else None,
                float(policy.config.kl_weight),
            )
    else:
        actions_hat, (mu_hat, log_sigma_x2_hat) = _run_model()
        loss, l1_val, kld_val = compute_fp32_act_loss_terms(
            actions_hat,
            batch[ACTION_FEATURE_KEY],
            batch[ACT_ADAPTIVE_PAD_KEY],
            mu_hat if policy.config.use_vae else None,
            log_sigma_x2_hat if policy.config.use_vae else None,
            float(policy.config.kl_weight),
        )
    return loss, {"loss": float(loss.detach().item()), "l1_loss": l1_val, "kld_loss": kld_val}


def project_act_dataset_batch(raw_batch: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Explicitly project raw LeRobot dataset batches to the 12D ACT whitelist.

    Drops auxiliary/target-leakage columns (such as ``action.delta_norm_12`` on
    ``Clean100`` ``causal12`` and ``observation.state_deployable_36d`` on fresh
    factory exports) plus non-model metadata columns BEFORE strict model-input
    validation. Never mutates the dataset or ``raw_batch`` on disk/in place.
    """
    for k in ACT_ADAPTIVE_WHITELIST_KEYS:
        _req(k in raw_batch, f"Missing required whitelisted ACT batch key: {k}")
    dropped_forbidden = sorted(k for k in FORBIDDEN_LEAK_FEATURES if k in raw_batch)
    projected = {k: raw_batch[k] for k in ACT_ADAPTIVE_WHITELIST_KEYS}
    return projected, dropped_forbidden


def prepare_batch_fast(
    batch: Mapping[str, Any],
    pre: Any,
    device: Any,
    *,
    require_unpadded: bool = True,
) -> dict[str, Any]:
    """Explicit 3-cam + 12D state/action whitelist rejecting 36D/delta leak features."""
    import torch

    for k in ACT_ADAPTIVE_WHITELIST_KEYS:
        _req(k in batch, f"Missing required whitelisted batch key: {k}")
    bad = [k for k in batch if k in FORBIDDEN_LEAK_FEATURES]
    _req(not bad, f"Forbidden non-whitelisted feature keys present: {bad}")
    sanitized = sanitize_conditioning_inputs_12d(batch, allow_target_keys=True, strict_reject_36d=True)
    batch = {**sanitized, ACT_ADAPTIVE_PAD_KEY: batch[ACT_ADAPTIVE_PAD_KEY]}
    non_blocking = device.type == "cuda"
    for k in IMAGE_FEATURE_KEYS:
        img = batch[k]
        _req(
            img.dtype == torch.uint8 and tuple(img.shape[1:]) == (3, 480, 480),
            f"Invalid RGB contract for {k}: {img.dtype} {tuple(img.shape)}",
        )
    _req(tuple(batch[STATE_FEATURE_KEY].shape[1:]) == (12,), f"Invalid state shape: {tuple(batch[STATE_FEATURE_KEY].shape)}")
    _req(
        tuple(batch[ACTION_FEATURE_KEY].shape[1:]) == (ACT_ADAPTIVE_CHUNK_SIZE, 12),
        f"Invalid action shape: {tuple(batch[ACTION_FEATURE_KEY].shape)}",
    )
    pad = batch[ACT_ADAPTIVE_PAD_KEY]
    _req(
        pad.dtype == torch.bool and tuple(pad.shape[1:]) == (ACT_ADAPTIVE_CHUNK_SIZE,),
        f"Invalid action_is_pad contract: {pad.dtype} {tuple(pad.shape)}",
    )
    if require_unpadded:
        _req(not bool(pad.any()), "Unexpected padded action in complete H30 window")

    clean: dict[str, Any] = {
        k: batch[k].to(device=device, non_blocking=non_blocking).to(dtype=torch.float32) / 255.0
        for k in IMAGE_FEATURE_KEYS
    }
    clean[STATE_FEATURE_KEY] = batch[STATE_FEATURE_KEY].to(device=device, non_blocking=non_blocking)
    clean[ACTION_FEATURE_KEY] = batch[ACTION_FEATURE_KEY].to(device=device, non_blocking=non_blocking)
    clean[ACT_ADAPTIVE_PAD_KEY] = pad.to(device=device, non_blocking=non_blocking)
    out = pre(clean)
    for fk in FORBIDDEN_LEAK_FEATURES:
        _req(fk not in out, f"Forbidden key leaked into preprocessed batch: {fk}")
    return {k: out[k] for k in ACT_ADAPTIVE_WHITELIST_KEYS}


# ---------------------------------------------------------------------------
# Checkpoint verification, atomic save (raw + EMA), & CPU resume checks
# ---------------------------------------------------------------------------
def verify_act_adaptive_checkpoint(
    ckpt_dir: str | Path,
    *,
    expected_step: int | None = None,
    expected_draws: int | None = None,
    expected_eff_batch: int | None = None,
    expected_kernel_mode: str | None = None,
    expected_seed: int = 1000,
    verify_files: bool = True,
) -> tuple[dict[str, Any], str]:
    """Verify adaptive ACT 14-file checkpoint (raw + EMA + optimizer/scheduler/EMA/RNG)."""
    ck = Path(ckpt_dir).expanduser().resolve()
    rcpt_p = ck / "checkpoint_receipt.json"
    _req(rcpt_p.is_file() and not rcpt_p.is_symlink(), f"Missing/symlinked checkpoint_receipt.json in {ck}")
    rcpt_sha = sha256_file(rcpt_p)
    r = json.loads(rcpt_p.read_text(encoding="utf-8"))

    eb = int(r.get("eff_batch", -1))
    pb = int(r.get("phys_batch", -1))
    step = int(r.get("step", -1))
    draws = int(r.get("sample_count", -1))
    km = str(r.get("kernel_mode", ""))
    _req(
        r.get("schema") == SCHEMA_ACT_ADAPTIVE_CHECKPOINT
        and r.get("status") == "complete"
        and r.get("strict_reload_state_dict_bitwise") is True
        and r.get("strict_reload_raw_ok") is True
        and r.get("strict_reload_ema_ok") is True
        and eb in ACT_ADAPTIVE_VALID_EFF_BATCHES
        and pb in ACT_ADAPTIVE_VALID_PHYS_BATCHES
        and eb % pb == 0
        and km in ACT_ADAPTIVE_VALID_KERNEL_MODES
        and step >= 1
        and draws > 0
        and int(r.get("drop_n_last_frames", -1)) == ACT_ADAPTIVE_DROP_N_LAST_FRAMES
        and int(r.get("chunk_size", -1)) == ACT_ADAPTIVE_CHUNK_SIZE
        and int(r.get("exec_horizon", -1)) == ACT_ADAPTIVE_EXEC_HORIZON
        and int(r.get("seed", -1)) == int(expected_seed),
        f"Invalid adaptive ACT checkpoint receipt metadata in {ck}",
    )
    if expected_step is not None:
        _req(step == int(expected_step), f"Step mismatch: {step} != {expected_step}")
    if expected_draws is not None:
        _req(draws == int(expected_draws), f"Draw count mismatch: {draws} != {expected_draws}")
    if expected_eff_batch is not None:
        _req(eb == int(expected_eff_batch), f"eff_batch mismatch: {eb} != {expected_eff_batch}")
    if expected_kernel_mode is not None:
        _req(km == str(expected_kernel_mode), f"kernel_mode mismatch: {km} != {expected_kernel_mode}")

    actual_files = {f.relative_to(ck).as_posix() for f in ck.rglob("*") if f.is_file() or f.is_symlink()}
    _req(
        actual_files == (ACT_ADAPTIVE_CHECKPOINT_FILES | {"checkpoint_receipt.json"}),
        f"Adaptive checkpoint file set mismatch in {ck}: {sorted(actual_files)}",
    )
    recorded = r.get("files")
    _req(isinstance(recorded, Mapping) and set(recorded.keys()) == ACT_ADAPTIVE_CHECKPOINT_FILES, "Receipt files keys mismatch")
    if verify_files:
        for rel in sorted(ACT_ADAPTIVE_CHECKPOINT_FILES):
            fp = ck / rel
            _req(fp.is_file() and not fp.is_symlink(), f"Missing/symlinked file in adaptive checkpoint: {rel}")
            actual_sha = sha256_file(fp)
            _req(actual_sha == str(recorded[rel]), f"Adaptive checkpoint SHA-256 mismatch for {rel}: {actual_sha}")
    return r, rcpt_sha


def validate_adaptive_resume_compatibility(
    old_rcpt: Mapping[str, Any],
    *,
    start_draws: int,
    phys_batch: int,
    eff_batch: int,
    precision: str,
    kernel_mode: str,
    lr_scale_mode: str,
    lr_main: float,
    lr_backbone: float,
    local_rows: Sequence[int] | np.ndarray | None = None,
) -> None:
    """Forbid silently resuming across mismatched batch, kernel, precision, or LR schedule."""
    _req(int(old_rcpt["sample_count"]) == int(start_draws), f"Resume sample_count mismatch: {old_rcpt['sample_count']} != {start_draws}")
    _req(int(start_draws) % int(eff_batch) == 0, "Cannot resume mid-short-step; start_draws must be multiple of eff_batch")
    _req(int(old_rcpt["eff_batch"]) == int(eff_batch), "Resume eff_batch mismatch (cross-batch resume forbidden)")
    _req(int(old_rcpt["phys_batch"]) == int(phys_batch), "Resume phys_batch mismatch")
    _req(str(old_rcpt["precision"]) == str(precision), "Resume precision mismatch")
    _req(str(old_rcpt["kernel_mode"]) == str(kernel_mode), "Resume kernel_mode mismatch")
    _req(str(old_rcpt["lr_scale_mode"]) == str(lr_scale_mode), "Resume lr_scale_mode mismatch")
    _req(abs(float(old_rcpt["lr_main_peak"]) - float(lr_main)) < 1e-12, "Resume lr_main_peak mismatch")
    _req(abs(float(old_rcpt["lr_backbone_peak"]) - float(lr_backbone)) < 1e-12, "Resume lr_backbone_peak mismatch")
    if local_rows is not None:
        arr = np.asarray(local_rows, dtype=np.int64)
        head_len = min(int(eff_batch), int(len(arr)))
        _req(
            list(old_rcpt.get("next_ids_head", []))[:head_len] == arr[:head_len].tolist(),
            "Resume next_ids_head anchor mismatch",
        )


def verify_act_adaptive_resume_state_cpu(
    ckpt_dir: str | Path,
    *,
    start_draws: int,
    phys_batch: int,
    eff_batch: int,
    precision: str,
    kernel_mode: str,
    lr_scale_mode: str,
    seed: int = 1000,
    expected_param_states: int = ACT_EXPECTED_ADAM_PARAM_STATES,
) -> dict[str, Any]:
    """CPU-only resume integrity proof: 14 files, AdamW 153, DrawWSD, EMA, and RNG digest."""
    import torch

    hparams = compute_adaptive_hyperparams(eff_batch, lr_scale_mode=lr_scale_mode)
    old_rcpt, rcpt_sha = verify_act_adaptive_checkpoint(
        ckpt_dir,
        expected_draws=start_draws,
        expected_eff_batch=eff_batch,
        expected_kernel_mode=kernel_mode,
        expected_seed=seed,
        verify_files=True,
    )
    validate_adaptive_resume_compatibility(
        old_rcpt,
        start_draws=start_draws,
        phys_batch=phys_batch,
        eff_batch=eff_batch,
        precision=precision,
        kernel_mode=kernel_mode,
        lr_scale_mode=lr_scale_mode,
        lr_main=float(hparams["lr_main"]),
        lr_backbone=float(hparams["lr_backbone"]),
    )
    step = int(old_rcpt["step"])
    ck = Path(ckpt_dir).expanduser().resolve()
    st = torch.load(ck / "training_state.pt", map_location="cpu", weights_only=True)
    _req(
        int(st["step"]) == step
        and int(st["sample_count"]) == int(start_draws)
        and int(st["eff_batch"]) == int(eff_batch)
        and int(st["phys_batch"]) == int(phys_batch)
        and str(st["precision"]) == str(precision)
        and str(st["kernel_mode"]) == str(kernel_mode)
        and str(st["lr_scale_mode"]) == str(lr_scale_mode),
        "Resume training_state metadata mismatch",
    )
    opt_info = verify_act_optimizer_state(st["optimizer"], expected_step=step, expected_param_states=expected_param_states)
    sched_sd = st.get("scheduler")
    _req(
        isinstance(sched_sd, Mapping)
        and int(sched_sd["draws_completed"]) == int(start_draws)
        and int(sched_sd["num_updates"]) == step,
        "Resume DrawWSDScheduler draws/step mismatch",
    )
    ema_sd = st.get("ema")
    _req(isinstance(ema_sd, Mapping) and int(ema_sd["num_updates"]) == step, "Resume EMA num_updates mismatch")
    rng_loaded = torch.load(ck / "rng_state.pt", map_location="cpu", weights_only=True)
    rng_sha = digest_rng(rng_loaded)
    _req(rng_sha == old_rcpt["rng_digest"], f"RNG digest mismatch in rng_state.pt: {rng_sha} != {old_rcpt['rng_digest']}")
    return {
        "checkpoint_receipt_sha256": rcpt_sha,
        "step": step,
        "sample_count": int(start_draws),
        **opt_info,
        "scheduler_draws_completed": int(sched_sd["draws_completed"]),
        "ema_num_updates": int(ema_sd["num_updates"]),
        "saved_rng_digest": rng_sha,
        "gpu_touched": False,
    }


def save_and_verify_act_adaptive_checkpoint(
    *,
    ckpt_dir: Path,
    model: Any,
    cfg: Any,
    pre: Any,
    post: Any,
    opt: Any,
    sched: DrawWSDScheduler,
    ema: Any,
    policy_cls: Any,
    probe: Mapping[str, Any],
    step: int,
    sample_count: int,
    target_milestone_draws: Sequence[int],
    phys_batch: int,
    eff_batch: int,
    precision: str,
    kernel_mode: str,
    video_backend: str,
    workers: int,
    prefetch: int,
    hparams: Mapping[str, Any],
    source_info: Mapping[str, Any],
    eligible_windows: int,
    seed: int,
    next_ids: list[int],
    rng_state: Mapping[str, Any],
    rng_sha: str,
    next_probe: str,
    device: Any,
) -> dict[str, Any]:
    """Atomically save raw + EMA checkpoints with 0-bit ``state_dict`` reload parity."""
    import torch
    from lerobot.policies.factory import make_pre_post_processors

    _req(not ckpt_dir.exists(), f"Refusing to overwrite existing checkpoint dir: {ckpt_dir}")
    tmp = ckpt_dir.with_name(f".{ckpt_dir.name}.partial.{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    raw_dir = tmp / "pretrained_model"
    ema_dir = tmp / "pretrained_model_ema"
    raw_dir.mkdir(parents=True)
    ema_dir.mkdir(parents=True)

    was_training = bool(model.training)
    model.eval()
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else None
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if device.type == "cuda" else None
    try:
        live_raw_sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            pred_raw = post(model.predict_action_chunk(probe).float()).cpu()
        model.save_pretrained(raw_dir)
        pre.save_pretrained(raw_dir, config_filename="policy_preprocessor.json")
        post.save_pretrained(raw_dir, config_filename="policy_postprocessor.json")

        with ema.average_parameters(model):
            live_ema_sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
            with torch.no_grad():
                pred_ema = post(model.predict_action_chunk(probe).float()).cpu()
            model.save_pretrained(ema_dir)
            pre.save_pretrained(ema_dir, config_filename="policy_preprocessor.json")
            post.save_pretrained(ema_dir, config_filename="policy_postprocessor.json")

        torch.save(
            {
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "ema": ema.state_dict(),
                "step": int(step),
                "sample_count": int(sample_count),
                "eff_batch": int(eff_batch),
                "phys_batch": int(phys_batch),
                "grad_accum": int(eff_batch) // int(phys_batch),
                "precision": str(precision),
                "kernel_mode": str(kernel_mode),
                "video_backend": str(video_backend),
                "lr_scale_mode": str(hparams["lr_scale_mode"]),
                "lr_main_peak": float(hparams["lr_main"]),
                "lr_backbone_peak": float(hparams["lr_backbone"]),
                "ema_decay": float(hparams["ema_decay"]),
                "ema_update_after_step": int(hparams["ema_update_after_step"]),
                "seed": int(seed),
            },
            tmp / "training_state.pt",
        )
        torch.save(rng_state, tmp / "rng_state.pt")

        dev_str = str(device)
        probe_max_diffs: dict[str, float] = {}
        for label, sub_dir, ref, ref_sd in (
            ("raw", raw_dir, pred_raw, live_raw_sd),
            ("ema", ema_dir, pred_ema, live_ema_sd),
        ):
            reloaded = policy_cls.from_pretrained(sub_dir, config=cfg, local_files_only=True, strict=True).to(dev_str).eval()
            rel_sd = reloaded.state_dict()
            _req(set(rel_sd.keys()) == set(ref_sd.keys()), f"Reload state_dict key mismatch for {label}")
            for k, v_ref in ref_sd.items():
                v_rel = rel_sd[k].detach().cpu().contiguous()
                _req(torch.equal(v_ref, v_rel), f"Non-bitwise weight mismatch for {label} tensor {k}")
            _, post2 = make_pre_post_processors(cfg, pretrained_path=sub_dir)
            with torch.no_grad():
                after = post2(reloaded.predict_action_chunk(probe).float()).cpu()
                after_repeat = post2(reloaded.predict_action_chunk(probe).float()).cpu()
            diff_max = float((ref - after).abs().max().item())
            probe_max_diffs[label] = diff_max
            _req(
                tuple(after.shape) == (1, ACT_ADAPTIVE_CHUNK_SIZE, 12) and bool(torch.isfinite(after).all()),
                f"Invalid reload probe shape/values for {label}",
            )
            if kernel_mode == "eager":
                _req(torch.equal(ref, after), f"Strict eager reload probe mismatch for {label}")
            else:
                _req(
                    torch.allclose(ref, after, atol=1e-4, rtol=1e-4) and torch.equal(after, after_repeat),
                    f"Strict fast_equiv reload probe mismatch for {label} (max_diff={diff_max})",
                )
            del reloaded, post2, rel_sd
        if device.type == "cuda":
            torch.cuda.empty_cache()

        files = {f.relative_to(tmp).as_posix(): sha256_file(f) for f in sorted(tmp.rglob("*")) if f.is_file()}
        _req(set(files) == ACT_ADAPTIVE_CHECKPOINT_FILES, f"Unexpected checkpoint file set: {sorted(files)}")

        receipt = {
            "schema": SCHEMA_ACT_ADAPTIVE_CHECKPOINT,
            "status": "complete",
            "step": int(step),
            "sample_count": int(sample_count),
            "target_milestone_draws": [int(m) for m in target_milestone_draws],
            "eff_batch": int(eff_batch),
            "phys_batch": int(phys_batch),
            "grad_accum": int(eff_batch) // int(phys_batch),
            "precision": str(precision),
            "kernel_mode": str(kernel_mode),
            "video_backend": str(video_backend),
            "workers": int(workers),
            "prefetch": int(prefetch),
            "drop_n_last_frames": ACT_ADAPTIVE_DROP_N_LAST_FRAMES,
            "eligible_windows": int(eligible_windows),
            "chunk_size": ACT_ADAPTIVE_CHUNK_SIZE,
            "exec_horizon": ACT_ADAPTIVE_EXEC_HORIZON,
            "seed": int(seed),
            "lr_scale_mode": str(hparams["lr_scale_mode"]),
            "lr_scale_factor": float(hparams["lr_scale_factor"]),
            "lr_main_peak": float(hparams["lr_main"]),
            "lr_backbone_peak": float(hparams["lr_backbone"]),
            "ema_decay": float(hparams["ema_decay"]),
            "ema_update_after_step": int(hparams["ema_update_after_step"]),
            "ema_half_life_draws": float(hparams["ema_half_life_draws"]),
            "ema_num_updates": int(ema.num_updates),
            "wsd_draws_schedule": {
                "warmup_draws": int(hparams["warmup_draws"]),
                "stable_draws": int(hparams["stable_draws"]),
                "decay_draws": int(hparams["decay_draws"]),
                "total_wsd_draws": int(hparams["total_wsd_draws"]),
                "min_lr_ratio": float(hparams["min_lr_ratio"]),
            },
            "source": dict(source_info),
            "next_ids_count": len(next_ids),
            "next_ids_head": next_ids[: int(eff_batch)],
            "next_ids_sha": ids_digest(next_ids),
            "rng_digest": rng_sha,
            "next_rng_probe": next_probe,
            "strict_reload_state_dict_bitwise": True,
            "strict_reload_raw_ok": True,
            "strict_reload_ema_ok": True,
            "strict_reload_probe_max_abs_diff": probe_max_diffs,
            "files": files,
        }
        save_json_exclusive(tmp / "checkpoint_receipt.json", receipt)
        os.replace(tmp, ckpt_dir)
        return receipt
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp)
        raise
    finally:
        if device.type == "cuda" and prev_matmul_tf32 is not None and prev_cudnn_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if was_training:
            model.train()


def run_act_adaptive_worker(
    *,
    dataset_dir: Path,
    output_dir: Path,
    sha256_manifest_path: Path | None,
    phys_batch: int = 24,
    eff_batch: int = 96,
    workers: int = 8,
    prefetch: int = 2,
    start_draws: int = 0,
    target_draws: int = ACT_ADAPTIVE_TARGET_DRAWS_DEFAULT,
    milestone_draws: Sequence[int] | None = None,
    resume_dir: Path | None = None,
    precision: str = "bf16_fp32loss",
    kernel_mode: str = "fast_equiv",
    video_backend: str = "torchcodec",
    lr_scale_mode: str = "sqrt",
    seed: int = 1000,
    idle_mib: float = 0.0,
    max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    backbone_path: Path | None = None,
    exact_benchmark: bool = True,
    log_freq: int = 25,
) -> dict[str, Any]:
    """Owned offline GPU worker for portable ACT Adaptive v2 training/resume."""
    from bimanual_so101.core.ownership import check_canonical_owner_pid

    owner_ok, owner_diag = check_canonical_owner_pid("ACT_OWNER_PID")
    _req(owner_ok, f"ACT adaptive worker requires ACT_OWNER_PID: {json.dumps(owner_diag, sort_keys=True)}")
    _req(os.environ.get("CUDA_VISIBLE_DEVICES") != "", "ACT adaptive worker refuses empty CUDA_VISIBLE_DEVICES")
    _req(
        os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "ACT adaptive worker requires HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1",
    )
    _req(
        0 <= int(start_draws) < int(target_draws) <= ACT_ADAPTIVE_WSD_TOTAL_DRAWS,
        f"Invalid start_draws/target_draws: {start_draws} -> {target_draws}",
    )
    _req(
        (int(start_draws) == 0) == (resume_dir is None),
        "start_draws>0 requires --resume; start_draws==0 forbids --resume",
    )
    _req(phys_batch in ACT_ADAPTIVE_VALID_PHYS_BATCHES, f"Unsupported phys_batch={phys_batch}")
    _req(eff_batch in ACT_ADAPTIVE_VALID_EFF_BATCHES and eff_batch % phys_batch == 0, "Invalid eff_batch/phys_batch pair")
    _req(precision in ACT_ADAPTIVE_VALID_PRECISIONS, f"Unsupported precision={precision!r}")
    _req(kernel_mode in ACT_ADAPTIVE_VALID_KERNEL_MODES, f"Unsupported kernel_mode={kernel_mode!r}")
    _req(video_backend in ACT_ADAPTIVE_VALID_VIDEO_BACKENDS, f"Unsupported video_backend={video_backend!r}")

    os.environ["LEROBOT_VIDEO_DECODER_CACHE_SIZE"] = str(ACT_ADAPTIVE_VIDEO_DECODER_CACHE_SIZE)
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.datasets.factory import IMAGENET_STATS
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.optim.ema import EMA, ConstantEMAConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from torch.utils.data import DataLoader

    _req(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 unavailable")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))

    src = verify_clean100_dataset_and_backbone(
        dataset_dir,
        sha256_manifest_path=sha256_manifest_path,
        full_verify=True,
        backbone_path=backbone_path,
        verify_backbone=True,
        require_native_backbone_cache=True,
        exact_benchmark=exact_benchmark,
    )
    recipe = ACTAdaptive1792kRecipe()
    hparams = compute_adaptive_hyperparams(eff_batch, lr_scale_mode=lr_scale_mode, target_draws=target_draws)

    cfg = ACTConfig(
        device="cuda:0",
        push_to_hub=False,
        chunk_size=recipe.chunk_size,
        n_action_steps=recipe.n_action_steps,
        vision_backbone=recipe.vision_backbone,
        pretrained_backbone_weights=recipe.pretrained_backbone_weights,
        temporal_ensemble_coeff=None,
        optimizer_lr=float(hparams["lr_main"]),
        optimizer_lr_backbone=float(hparams["lr_backbone"]),
        optimizer_weight_decay=float(hparams["weight_decay"]),
        optimizer_fused=True,
        input_features={
            **{k: PolicyFeature(FeatureType.VISUAL, (3, 480, 480)) for k in IMAGE_FEATURE_KEYS},
            STATE_FEATURE_KEY: PolicyFeature(FeatureType.STATE, (12,)),
        },
        output_features={ACTION_FEATURE_KEY: PolicyFeature(FeatureType.ACTION, (12,))},
    )
    cfg.validate_features()
    validate_policy_input_allowlist(cfg.input_features, policy_type="act")

    ds = LeRobotDataset(
        "local/clean100",
        root=dataset_dir,
        delta_timestamps={ACTION_FEATURE_KEY: [i / float(ACT_ADAPTIVE_FPS) for i in range(ACT_ADAPTIVE_CHUNK_SIZE)]},
        video_backend=video_backend,
        return_uint8=True,
    )
    sampler = EpisodeAwareSampler(
        ds.meta.episodes["dataset_from_index"],
        ds.meta.episodes["dataset_to_index"],
        drop_n_last_frames=ACT_ADAPTIVE_DROP_N_LAST_FRAMES,
        shuffle=False,
    )
    ids = np.asarray(sampler.indices, dtype=np.int64)
    if exact_benchmark:
        _req(len(ids) == CLEAN100_H30_WINDOW_COUNT and int(ids[0]) == 0, f"Unexpected H30 window count: {len(ids)}")

    stats0 = json.loads((Path(dataset_dir) / "meta" / "stats.json").read_text(encoding="utf-8"))
    stats = {
        k: {fk: torch.tensor(fv, dtype=torch.float32) for fk, fv in stats0[k].items()}
        for k in (*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY, ACTION_FEATURE_KEY)
    }
    for k in IMAGE_FEATURE_KEYS:
        for field_name, val in IMAGENET_STATS.items():
            stats[k][field_name] = torch.tensor(val, dtype=torch.float32)

    rows = build_deterministic_sample_order(ids, int(target_draws) + int(eff_batch), seed=int(seed))
    local_rows = rows[int(start_draws) : int(target_draws)]

    start_step = 0
    old_rcpt: dict[str, Any] | None = None
    if int(start_draws) > 0:
        assert resume_dir is not None
        old_rcpt, _ = verify_act_adaptive_checkpoint(
            resume_dir,
            expected_draws=int(start_draws),
            expected_eff_batch=int(eff_batch),
            expected_kernel_mode=kernel_mode,
            expected_seed=int(seed),
            verify_files=True,
        )
        validate_adaptive_resume_compatibility(
            old_rcpt,
            start_draws=int(start_draws),
            phys_batch=int(phys_batch),
            eff_batch=int(eff_batch),
            precision=precision,
            kernel_mode=kernel_mode,
            lr_scale_mode=lr_scale_mode,
            lr_main=float(hparams["lr_main"]),
            lr_backbone=float(hparams["lr_backbone"]),
            local_rows=local_rows,
        )
        start_step = int(old_rcpt["step"])

    steps = plan_training_steps(int(start_draws), int(target_draws), int(phys_batch), int(eff_batch), start_step=start_step)
    milestone_map, milestone_schedule = resolve_milestone_plan(steps, milestone_draws, int(start_draws), int(target_draws))

    batch_indices: list[list[int]] = []
    pos = 0
    for st in steps:
        for ms in st["micro_sizes"]:
            batch_indices.append(local_rows[pos : pos + ms].tolist())
            pos += ms
    _req(pos == len(local_rows), "Batch sampler index count mismatch")

    dl_kwargs: dict[str, Any] = {
        "batch_sampler": batch_indices,
        "num_workers": int(workers),
        "pin_memory": True,
        "generator": torch.Generator().manual_seed(int(seed)),
    }
    if int(workers) > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = int(prefetch)
    loader = DataLoader(ds, **dl_kwargs)
    it = iter(loader)

    device = torch.device("cuda:0")
    if int(start_draws) > 0:
        assert resume_dir is not None
        model = ACTPolicy.from_pretrained(Path(resume_dir) / "pretrained_model", config=cfg, local_files_only=True, strict=True).to(device)
        pre, post = make_pre_post_processors(cfg, pretrained_path=Path(resume_dir) / "pretrained_model")
    else:
        model = ACTPolicy(cfg).to(device)
        pre, post = make_act_pre_post_processors(cfg, stats)

    param_count = sum(int(p.numel()) for p in model.parameters())
    _req(param_count == ACT_ADAPTIVE_NATIVE_PARAM_COUNT, f"Unexpected ACT param count: {param_count}")
    apply_kernel_mode(model, kernel_mode)

    opt = cfg.get_optimizer_preset().build(model.get_optim_params())
    sched = DrawWSDScheduler(
        opt,
        warmup_draws=int(hparams["warmup_draws"]),
        stable_draws=int(hparams["stable_draws"]),
        decay_draws=int(hparams["decay_draws"]),
        min_lr_ratio=float(hparams["min_lr_ratio"]),
    )
    ema = EMA(
        model,
        ConstantEMAConfig(
            decay=float(hparams["ema_decay"]),
            update_after_step=int(hparams["ema_update_after_step"]),
        ),
    )

    probe_dl = DataLoader(ds, batch_size=1, sampler=[0], num_workers=0, generator=torch.Generator().manual_seed(int(seed)))
    probe_raw = next(iter(probe_dl))
    probe_proj, probe_dropped_aux = project_act_dataset_batch(probe_raw)
    probe_x = prepare_batch_fast(probe_proj, pre, device, require_unpadded=True)
    probe = {k: v.detach().clone() for k, v in probe_x.items() if k in (*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY)}
    del probe_dl, probe_raw, probe_proj, probe_x

    if int(start_draws) > 0:
        assert resume_dir is not None and old_rcpt is not None
        state = torch.load(Path(resume_dir) / "training_state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(state["optimizer"])
        verify_act_optimizer_state(opt.state_dict(), expected_step=start_step, expected_param_states=ACT_EXPECTED_ADAM_PARAM_STATES)
        sched.load_state_dict(state["scheduler"])
        _req(int(sched.draws_completed) == int(start_draws) and int(sched.num_updates) == start_step, "Resume scheduler mismatch")
        ema.load_state_dict(state["ema"])
        _req(int(ema.num_updates) == start_step, "Resume EMA num_updates mismatch")
        rng_loaded = torch.load(Path(resume_dir) / "rng_state.pt", map_location="cpu", weights_only=True)
        _req(digest_rng(rng_loaded) == old_rcpt["rng_digest"], "Resume RNG digest mismatch")
        restore_rng(rng_loaded)
        _req(rng_probe() == old_rcpt["next_rng_probe"], "Resume RNG next probe mismatch")
        del state, rng_loaded

    tracked_head = model.model.action_head.weight.detach().cpu().clone()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    metrics_path = out_root / "metrics.jsonl"
    saved_milestones: list[dict[str, Any]] = []
    min_l1, min_kld, max_kld = float("inf"), float("inf"), float("-inf")
    t_start = time.perf_counter()
    try:
        with metrics_path.open("a", encoding="utf-8") as mf:
            local_pos = 0
            for idx_0, st in enumerate(steps):
                u = int(st["step"])
                step_draws = int(st["step_draws"])
                draws_after = int(st["draws_after"])
                opt.zero_grad(set_to_none=True)
                lrs_used = sched.apply_current_lr()
                loss_sum = l1_sum = kld_sum = 0.0
                for m_idx, expected_bs in enumerate(st["micro_sizes"]):
                    raw_b = next(it)
                    exp_slice = local_rows[local_pos : local_pos + expected_bs]
                    local_pos += expected_bs
                    _req(
                        np.array_equal(np.asarray(raw_b["index"], dtype=np.int64), exp_slice),
                        f"Anchor order mismatch at step {u} micro {m_idx}",
                    )
                    proj_b, _ = project_act_dataset_batch(raw_b)
                    x = prepare_batch_fast(proj_b, pre, device, require_unpadded=True)
                    weight = float(expected_bs) / float(step_draws)
                    loss, logs = compute_act_loss_safe(
                        model,
                        x,
                        precision,
                        kernel_mode=kernel_mode,
                        unpadded_hint=True,
                    )
                    (loss * weight).backward()
                    loss_sum += logs["loss"] * weight
                    l1_sum += logs["l1_loss"] * weight
                    kld_sum += logs["kld_loss"] * weight

                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), ACT_ADAPTIVE_GRAD_CLIP_NORM, error_if_nonfinite=True)
                gn_val = float(gn.detach().item())
                _req(gn_val > 0.0, f"Zero gradient norm at step {u}")
                opt.step()
                sched.step(step_draws)
                if step_draws != int(eff_batch):
                    prev_decay = ema.config.decay
                    ema.config.decay = ema_decay_for_draws(step_draws)
                    try:
                        ema.step(model)
                    finally:
                        ema.config.decay = prev_decay
                else:
                    ema.step(model)

                peak_res_mib = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
                _req(peak_res_mib + float(idle_mib) <= float(max_total_vram_mib), "VRAM reserved cap exceeded")
                min_l1 = min(min_l1, l1_sum)
                min_kld = min(min_kld, kld_sum)
                max_kld = max(max_kld, kld_sum)
                if idx_0 == 0 or u % int(log_freq) == 0 or u in milestone_map:
                    rec = {
                        "update": u,
                        "draws": draws_after,
                        "step_draws": step_draws,
                        "is_short_final": bool(st["is_short_final"]),
                        "loss": loss_sum,
                        "l1_loss": l1_sum,
                        "kld_loss": kld_sum,
                        "grad_norm": gn_val,
                        "lr_main": float(lrs_used[0]),
                        "lr_backbone": float(lrs_used[1]),
                        "peak_reserved_mib": peak_res_mib,
                        "elapsed_s": time.perf_counter() - t_start,
                    }
                    line = json.dumps(rec, allow_nan=False)
                    mf.write(line + "\n")
                    mf.flush()
                    print(line, flush=True)

                if u in milestone_map:
                    torch.cuda.synchronize()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    rng_state = capture_rng()
                    rng_sha = digest_rng(rng_state)
                    next_probe = rng_probe()
                    ckpt_dir = out_root / "checkpoints" / f"d{draws_after:07d}_u{u:06d}"
                    save_and_verify_act_adaptive_checkpoint(
                        ckpt_dir=ckpt_dir,
                        model=model,
                        cfg=cfg,
                        pre=pre,
                        post=post,
                        opt=opt,
                        sched=sched,
                        ema=ema,
                        policy_cls=ACTPolicy,
                        probe=probe,
                        step=u,
                        sample_count=draws_after,
                        target_milestone_draws=milestone_map[u],
                        phys_batch=int(phys_batch),
                        eff_batch=int(eff_batch),
                        precision=precision,
                        kernel_mode=kernel_mode,
                        video_backend=video_backend,
                        workers=int(workers),
                        prefetch=int(prefetch),
                        hparams=hparams,
                        source_info=src,
                        eligible_windows=len(ids),
                        seed=int(seed),
                        next_ids=rows[draws_after:].tolist(),
                        rng_state=rng_state,
                        rng_sha=rng_sha,
                        next_probe=next_probe,
                        device=device,
                    )
                    restore_rng(rng_state)
                    _, ck_sha = verify_act_adaptive_checkpoint(
                        ckpt_dir,
                        expected_step=u,
                        expected_draws=draws_after,
                        expected_eff_batch=int(eff_batch),
                        expected_kernel_mode=kernel_mode,
                        expected_seed=int(seed),
                        verify_files=True,
                    )
                    saved_milestones.append(
                        {
                            "step": u,
                            "draws": draws_after,
                            "target_milestone_draws": milestone_map[u],
                            "checkpoint": str(ckpt_dir.resolve()),
                            "checkpoint_receipt_sha": ck_sha,
                            "rng_digest": rng_sha,
                        }
                    )
    finally:
        if hasattr(it, "_shutdown_workers"):
            try:
                it._shutdown_workers()
            except Exception:
                pass

    final_step = int(steps[-1]["step"])
    _req(float((model.model.action_head.weight.detach().cpu() - tracked_head).abs().max().item()) > 0.0, "Model did not move")
    verify_act_optimizer_state(opt.state_dict(), expected_step=final_step, expected_param_states=ACT_EXPECTED_ADAM_PARAM_STATES)
    phase = {
        "schema": SCHEMA_ACT_ADAPTIVE_PHASE,
        "status": "pass",
        "start_draws": int(start_draws),
        "target_draws": int(target_draws),
        "final_step": final_step,
        "sample_count": int(target_draws),
        "eff_batch": int(eff_batch),
        "phys_batch": int(phys_batch),
        "grad_accum": int(eff_batch) // int(phys_batch),
        "kernel_mode": kernel_mode,
        "precision": precision,
        "video_backend": video_backend,
        "lr_scale_mode": lr_scale_mode,
        "adaptive_hyperparams": hparams,
        "milestone_schedule": milestone_schedule,
        "local_sample_order_sha": ids_digest(local_rows),
        "milestones": saved_milestones,
        "checkpoint": saved_milestones[-1]["checkpoint"],
        "checkpoint_receipt_sha": saved_milestones[-1]["checkpoint_receipt_sha"],
        "min_l1_loss": min_l1,
        "min_kld_loss": min_kld,
        "max_kld_loss": max_kld,
        "peak_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)),
        "wall_s": time.perf_counter() - t_start,
        "resume_rng_verified": bool(int(start_draws) > 0),
        "adam_state_count": len(opt.state),
        "projected_dropped_aux_features": probe_dropped_aux,
        "policy_score": None,
    }
    save_json_exclusive(out_root / "phase_receipt.json", phase)
    return phase


# ---------------------------------------------------------------------------
# Portable exposure-aware dev4/dev8/dev12 locked40 selector & eval binding
# ---------------------------------------------------------------------------
def rank_act_adaptive_dev_receipt(doc: Mapping[str, Any], draws: int, step: int, variant: str) -> tuple[int, ...]:
    """Rank an adaptive ACT dev receipt (primary ``RW1650+retreat``, secondary ``strict1050``)."""
    _req(variant in ("raw", "ema"), f"Invalid variant: {variant!r}")
    results = doc["results"]
    rw_retreat = sum(bool(x["real_world_passed"]) and bool(x["retreat_bonus"]) for x in results)
    s = doc["summary"]
    rw_sc = s["rw_stage_counts"]
    st_sc = s["strict_stage_counts"]
    return (
        int(rw_retreat),
        int(s["strict_1050_success"]),
        int(s["rw_success"]),
        int(rw_sc["basket_settled"]),
        int(rw_sc["handover"]),
        int(rw_sc["lift"]),
        int(rw_sc["pickup"]),
        int(st_sc["placement"]),
        int(st_sc["handover"]),
        int(st_sc["lift"]),
        int(st_sc["pickup"]),
        -int(s["guard_failure_count"]),
        -int(draws),
        -int(step),
        1 if variant == "raw" else 0,
    )


def validate_act_adaptive_selection_candidate(
    ckpt_dir: str | Path,
    variant: str,
    dev_receipt_path: str | Path,
    dev_exit_path: str | Path,
    *,
    verify_checkpoint_files: bool = True,
) -> dict[str, Any]:
    """Validate one adaptive ACT ``(ckpt_dir, variant, dev_receipt, dev_exit)`` candidate."""
    _req(variant in ("raw", "ema"), f"Invalid variant: {variant!r}")
    ck = Path(ckpt_dir)
    dev_p = Path(dev_receipt_path)
    dev_exit_p = Path(dev_exit_path)
    rcpt, ck_sha = verify_act_adaptive_checkpoint(ck, verify_files=verify_checkpoint_files)
    dev_sha = sha256_file(dev_p)
    dev_exit_sha = sha256_file(dev_exit_p)
    dev = json.loads(dev_p.read_text(encoding="utf-8"))
    de = json.loads(dev_exit_p.read_text(encoding="utf-8"))

    _req(
        de.get("status") == "pass"
        and int(de.get("exit_code", -1)) == 0
        and de.get("cleanup_completed") is True
        and de.get("receipt_sha") == dev_sha
        and float(de.get("after_vram_mib", 1e9)) < ACT_ADAPTIVE_IDLE_VRAM_MAX_MIB,
        f"Dev exit receipt failed for {dev_p}",
    )
    _req(
        dev.get("status") == "completed"
        and dev.get("checkpoint_receipt_sha") == ck_sha
        and dev.get("variant") == variant
        and dev.get("cleanup_completed") is True
        and not dev.get("vram_guard", {}).get("breached"),
        f"Dev receipt invalid for {dev_p}",
    )
    phase = str(dev["phase"])
    _req(phase in ("dev4", "dev8", "dev12"), f"Selection phase must be dev4/dev8/dev12, got {phase!r}")
    step = int(rcpt["step"])
    draws = int(rcpt["sample_count"])
    rank = list(rank_act_adaptive_dev_receipt(dev, draws, step, variant))
    return {
        "step": step,
        "draws": draws,
        "eff_batch": int(rcpt["eff_batch"]),
        "kernel_mode": str(rcpt["kernel_mode"]),
        "variant": variant,
        "phase": phase,
        "seed_contract": list(dev["seed_contract"]),
        "checkpoint_sha": ck_sha,
        "dev_sha": dev_sha,
        "dev_exit_sha": dev_exit_sha,
        "dev_rank": rank,
        "summary": {
            "rw_retreat_success": rank[0],
            "strict_1050_success": rank[1],
            "rw_success": rank[2],
            "guard_failure_count": -rank[11],
        },
    }


def choose_act_adaptive_locked40_candidate(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Select the top adaptive ACT candidate sharing a single phase and seed contract."""
    if not candidates:
        return None
    phases = {str(c["phase"]) for c in candidates}
    seeds = {tuple(c["seed_contract"]) for c in candidates}
    _req(len(phases) == 1 and len(seeds) == 1, f"All candidates must share one phase/seed contract: {phases}")
    best = max(candidates, key=lambda c: tuple(c["dev_rank"]))
    if max(best["dev_rank"][:11]) <= 0:
        return None
    return dict(best)


def select_act_adaptive_locked40_plan(
    candidate_groups: Sequence[Sequence[str | Path]],
    *,
    output_path: str | Path | None = None,
    verify_checkpoint_files: bool = True,
    evidence_root: str | Path | None = None,
) -> dict[str, Any]:
    """Emit a portable exposure-aware adaptive ACT ``locked40`` selection JSON."""
    _req(bool(candidate_groups), "At least one --adaptive-candidate group is required")
    for g in candidate_groups:
        _req(len(g) == 4, f"Expected [ckpt_dir, variant, dev_receipt, dev_exit], got {len(g)} entries")
    candidates = [
        validate_act_adaptive_selection_candidate(*g, verify_checkpoint_files=verify_checkpoint_files)
        for g in candidate_groups
    ]
    best = choose_act_adaptive_locked40_candidate(candidates)

    relative_groups: list[list[str]] = []
    if verify_checkpoint_files:
        _req(evidence_root is not None, "Official adaptive selection requires an explicit --evidence-root")
        root = Path(evidence_root).resolve(strict=True)
        for ck, variant, dev_p, dev_exit_p in candidate_groups:
            relative_groups.append(
                [
                    Path(ck).resolve(strict=True).relative_to(root).as_posix(),
                    str(variant),
                    Path(dev_p).resolve(strict=True).relative_to(root).as_posix(),
                    Path(dev_exit_p).resolve(strict=True).relative_to(root).as_posix(),
                ]
            )
    res: dict[str, Any] = {
        "schema": SCHEMA_ACT_ADAPTIVE_SELECTION,
        "status": "selected" if best is not None else "hold_no_dev_stage_progress",
        "locked40_untouched_at_selection": True,
        "checkpoint_files_verified": bool(verify_checkpoint_files),
        "diagnostic_only": not bool(verify_checkpoint_files),
        "candidate_paths_relative_to_evidence_root": relative_groups,
        "selector_source_sha256": sha256_file(Path(__file__)),
        "primary_metric": "RW1650 basket settled AND retreat_bonus",
        "ranking_rule": ACT_ADAPTIVE_RANKING_RULE,
        "selection_phase": candidates[0]["phase"],
        "milestones": candidates,
        "selected_step": best["step"] if best is not None else None,
        "selected_draws": best["draws"] if best is not None else None,
        "selected_eff_batch": best["eff_batch"] if best is not None else None,
        "selected_kernel_mode": best["kernel_mode"] if best is not None else None,
        "selected_variant": best["variant"] if best is not None else None,
        "selected_checkpoint_sha": best["checkpoint_sha"] if best is not None else None,
    }
    if output_path is not None:
        save_json_exclusive(output_path, res)
    return res


def validate_act_adaptive_locked40_binding(
    selection_path: str | Path,
    *,
    evidence_root: str | Path,
    policy_path: str | Path,
    expected_selection_sha: str,
) -> dict[str, Any]:
    """Reconstruct portable adaptive ACT selection from ``evidence_root`` and verify ``policy_path``."""
    sel_p = Path(selection_path)
    _req(sha256_file(sel_p) == expected_selection_sha, "Adaptive ACT selection file SHA mismatch")
    sel = json.loads(sel_p.read_text(encoding="utf-8"))
    _req(
        sel.get("schema") == SCHEMA_ACT_ADAPTIVE_SELECTION
        and sel.get("status") == "selected"
        and sel.get("checkpoint_files_verified") is True
        and sel.get("diagnostic_only") is False
        and sel.get("locked40_untouched_at_selection") is True
        and sel.get("selector_source_sha256") == sha256_file(Path(__file__)),
        "Official adaptive ACT locked40 requires non-diagnostic full checkpoint verification",
    )
    root = Path(evidence_root).resolve(strict=True)
    groups = sel.get("candidate_paths_relative_to_evidence_root")
    _req(isinstance(groups, list) and len(groups) >= 1, "Missing portable adaptive candidate groups")
    actual_groups: list[list[Any]] = []
    for group in groups:
        _req(isinstance(group, list) and len(group) == 4, "Invalid adaptive candidate group")
        ck_rel, variant, dev_rel, dev_ex_rel = group
        resolved_triplet = []
        for rel in (ck_rel, dev_rel, dev_ex_rel):
            p = Path(rel)
            _req(not p.is_absolute() and ".." not in p.parts, f"Nonportable evidence path: {rel!r}")
            rp = (root / p).resolve(strict=True)
            rp.relative_to(root)
            resolved_triplet.append(rp)
        actual_groups.append([resolved_triplet[0], str(variant), resolved_triplet[1], resolved_triplet[2]])
    rebuilt = select_act_adaptive_locked40_plan(actual_groups, evidence_root=root, verify_checkpoint_files=True)
    _req(rebuilt == sel, "Adaptive ACT selection no longer reconstructs from exact local evidence")

    chosen_idx = max(range(len(rebuilt["milestones"])), key=lambda i: tuple(rebuilt["milestones"][i]["dev_rank"]))
    chosen_ck = Path(actual_groups[chosen_idx][0])
    chosen_var = str(rebuilt["selected_variant"])
    expected_subdir = "pretrained_model_ema" if chosen_var == "ema" else "pretrained_model"
    expected_policy = (chosen_ck / expected_subdir).resolve(strict=True)
    _req(
        Path(policy_path).resolve(strict=True) == expected_policy,
        f"Adaptive ACT locked40 model must match selected {expected_subdir}: got {policy_path}",
    )
    return {
        "schema": SCHEMA_ACT_ADAPTIVE_SELECTION,
        "selection_sha256": expected_selection_sha,
        "selected_step": int(rebuilt["selected_step"]),
        "selected_draws": int(rebuilt["selected_draws"]),
        "selected_eff_batch": int(rebuilt["selected_eff_batch"]),
        "selected_kernel_mode": str(rebuilt["selected_kernel_mode"]),
        "selected_variant": chosen_var,
        "selected_checkpoint_sha256": str(rebuilt["selected_checkpoint_sha"]),
        "checkpoint_files_reverified": True,
        "diagnostic_only": False,
    }


__all__ = [
    "ACT_ADAPTIVE_CHECKPOINT_FILES",
    "ACT_ADAPTIVE_CHUNK_SIZE",
    "ACT_ADAPTIVE_DEV8_SEEDS",
    "ACT_ADAPTIVE_DROP_N_LAST_FRAMES",
    "ACT_ADAPTIVE_EXEC_HORIZON",
    "ACT_ADAPTIVE_MILESTONE_DRAWS",
    "ACT_ADAPTIVE_RANKING_RULE",
    "ACT_ADAPTIVE_TARGET_DRAWS_DEFAULT",
    "ACT_ADAPTIVE_VALID_EFF_BATCHES",
    "ACT_ADAPTIVE_VALID_KERNEL_MODES",
    "ACT_ADAPTIVE_VALID_LR_SCALE_MODES",
    "ACT_ADAPTIVE_VALID_PHYS_BATCHES",
    "ACT_ADAPTIVE_VALID_PRECISIONS",
    "ACT_ADAPTIVE_VALID_VIDEO_BACKENDS",
    "ACT_ADAPTIVE_WSD_TOTAL_DRAWS",
    "SCHEMA_ACT_ADAPTIVE_CHECKPOINT",
    "SCHEMA_ACT_ADAPTIVE_PHASE",
    "SCHEMA_ACT_ADAPTIVE_SELECTION",
    "DrawWSDScheduler",
    "apply_kernel_mode",
    "choose_act_adaptive_locked40_candidate",
    "compute_act_loss_safe",
    "compute_adaptive_hyperparams",
    "compute_fp32_act_loss_terms",
    "ema_decay_for_draws",
    "fast_act_model_forward",
    "plan_training_steps",
    "prepare_batch_fast",
    "project_act_dataset_batch",
    "rank_act_adaptive_dev_receipt",
    "resolve_milestone_plan",
    "run_act_adaptive_worker",
    "save_and_verify_act_adaptive_checkpoint",
    "select_act_adaptive_locked40_plan",
    "validate_act_adaptive_locked40_binding",
    "validate_act_adaptive_selection_candidate",
    "validate_adaptive_resume_compatibility",
    "verify_act_adaptive_checkpoint",
    "verify_act_adaptive_resume_state_cpu",
    "wsd_multiplier_at_draws",
]
