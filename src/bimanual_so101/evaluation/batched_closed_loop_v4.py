"""Candidate v4 pure-CPU evaluator core integrating draft safety guards and factory-exact mode.

Zero top-level ``isaaclab``, ``torch``, or ``warp`` imports so all unit tests and
``--dry-run`` plans execute cleanly under ``CUDA_VISIBLE_DEVICES=""``.

Key upgrades over ``batched_closed_loop.py`` (kept untouched):
1. Integrates read-only safety primitives from ``eval_safety_guards_draft.py``:
   - ``build_safe_wave_commands`` holds finished/inactive lanes at ``prev_cmd_12`` (or latest
     measured ``q_12``) and trailing padded lanes at ``folded_home_v1`` (never ``np.zeros(12)``).
   - ``init_guard_failure`` / pre-done trackers stop failing slots BEFORE ``tick=0`` so rejected
     slots never call ``step_obs_batch`` or step a rejected command.
   - ``ContactTelemetryInvalidError`` propagates immediately with raw contact evidence (never
     classified as an ordinary policy failure or treated as no-contact).
2. Factory-exact and reproducible ``N=1`` reference presets matching ``batched_factory.py``
   Stage 1 physics defaults and Stage 2 (lines ``1175-1398``) rendering cadence:
   - ``factory_exact``: ``num_envs=16`` (``4x4`` tiled ``1920x1920``), ``env_spacing=4.0 m``,
     ``render_warmup_frames=8`` (``9`` sequential cycles = ``27`` OVRTX steps @ ``t=0``),
     ``render_every_tick=True``, ``taa_flush_renders=0`` (``1`` sequential cycle = ``3`` OVRTX
     steps every 20 Hz tick), ``batch_camera_update=False``, ``reset_cameras_per_wave=False``,
     ``deterministic_physx=False``, ``settle_ticks=12``.
   - ``single_env_ref``: identical sequential rendering & factory physics at ``num_envs=1``
     (``480x480``), eliminating ``standalone_serial``'s cold-RTPT / prior-episode TAA ghosting.
3. Three-layer outcome comparator (``compare_reproducible_outcomes``) cleanly separating:
   - Layer 1: task outcome reproducibility (``ST900``, ``ST1050``, ``RW1650``, guards, stages)
   - Layer 2: trajectory and step-timing dispersion (diagnostic, non-blocking)
   - Layer 3: pixel stochasticity floor (``pixel_exactness_required=False``, non-blocking)

Note on solver telemetry: ``UnmaskedSubstepTelemetry`` in ``solver_guards.py`` is strictly
conditional on MJWarp (``newton_mjwarp``). Do NOT claim ``ov_physx`` lacks MJWarp post-step
substep samples.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import DEFAULT_TASK_PROMPT, M16_CAMERA_KEYS, M16_DECIMATION

from .batched_closed_loop_base import (
    EnvSlotState,
    _client_accepts_noise,
    _step_fn_kwargs_supported,
    summarize_split_results,
)
from .eval_safety_guards import (
    FOLDED_HOME_12,
    ContactTelemetryInvalidError,
    build_safe_wave_commands,
    capture_contact_telemetry_evidence,
    decode_contacts_with_raw_evidence,
    resolve_safe_step_targets_and_prestep_guards,
    revert_computed_vs_applied_failures,
    run_checked_reset_settle_substeps,
)
from .eval_semantics import (
    DEFAULT_MAX_RW_STEPS,
    DEFAULT_STRICT_900_STEPS,
    DEFAULT_STRICT_MAX_STEPS,
    EVAL_SEMANTICS_VERSION,
    DualEvalTracker,
    resolve_eval_noise_config,
    resolve_tick_render_plan,
    synthesize_deterministic_noise,
)

FACTORY_EXACT_ENV_SPACING_M: float = 4.0
FACTORY_EXACT_NUM_ENVS: int = 16
FACTORY_EXACT_WARMUP_FRAMES: int = 8
FACTORY_EXACT_SETTLE_TICKS: int = 12
REPRO_STAGE_KEYS: tuple[str, ...] = (
    "pickup",
    "lift",
    "handover",
    "basket_settled",
    "home_retreat",
    "success",
)
SUPPORTED_V4_RENDER_MODES: tuple[str, ...] = ("factory_exact", "single_env_ref", "custom")


class WallBudgetExceededError(RuntimeError):
    """Fail-closed exception raised when a bounded live evaluation exceeds ``max_wall_s``."""

    def __init__(
        self,
        *,
        elapsed_s: float,
        max_wall_s: float,
        stage: str,
        completed_count: int = 0,
    ) -> None:
        self.elapsed_s = float(elapsed_s)
        self.max_wall_s = float(max_wall_s)
        self.stage = str(stage)
        self.completed_count = int(completed_count)
        super().__init__(
            f"Wall budget exceeded at {self.stage}: {self.elapsed_s:.2f}s > {self.max_wall_s:.2f}s "
            f"(completed={self.completed_count})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_s": round(self.elapsed_s, 3),
            "max_wall_s": round(self.max_wall_s, 3),
            "stage": self.stage,
            "completed_count": self.completed_count,
        }


@dataclass(frozen=True)
class V4RenderPhysicsConfig:
    """Resolved rendering and physics configuration for candidate v4."""

    render_mode: str
    num_envs: int
    env_spacing_m: float
    render_warmup_frames: int
    render_every_tick: bool
    taa_flush_renders: int
    batch_camera_update: bool
    reset_cameras_per_wave: bool
    deterministic_physx: bool
    settle_ticks: int
    max_envs_per_render_product_env: str = "auto"

    @property
    def warmup_ovrtx_steps_t0(self) -> int:
        steps_per_cycle = 1 if self.batch_camera_update else len(M16_CAMERA_KEYS)
        return (1 + max(0, int(self.render_warmup_frames))) * steps_per_cycle

    @property
    def per_tick_ovrtx_steps(self) -> int:
        return 1 if self.batch_camera_update else len(M16_CAMERA_KEYS)

    @property
    def factory_physics_aligned(self) -> bool:
        return (
            not self.deterministic_physx
            and abs(float(self.env_spacing_m) - FACTORY_EXACT_ENV_SPACING_M) < 1e-9
            and int(self.settle_ticks) == FACTORY_EXACT_SETTLE_TICKS
        )

    @property
    def factory_render_aligned(self) -> bool:
        rp_ok = self.max_envs_per_render_product_env in ("", "auto", str(FACTORY_EXACT_NUM_ENVS))
        return (
            int(self.num_envs) == FACTORY_EXACT_NUM_ENVS
            and abs(float(self.env_spacing_m) - FACTORY_EXACT_ENV_SPACING_M) < 1e-9
            and int(self.render_warmup_frames) == FACTORY_EXACT_WARMUP_FRAMES
            and bool(self.render_every_tick)
            and int(self.taa_flush_renders) == 0
            and not bool(self.batch_camera_update)
            and not bool(self.reset_cameras_per_wave)
            and rp_ok
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "render_mode": self.render_mode,
            "num_envs": int(self.num_envs),
            "env_spacing_m": float(self.env_spacing_m),
            "render_warmup_frames": int(self.render_warmup_frames),
            "render_every_tick": bool(self.render_every_tick),
            "taa_flush_renders": int(self.taa_flush_renders),
            "batch_camera_update": bool(self.batch_camera_update),
            "reset_cameras_per_wave": bool(self.reset_cameras_per_wave),
            "deterministic_physx": bool(self.deterministic_physx),
            "settle_ticks": int(self.settle_ticks),
            "max_envs_per_render_product_env": self.max_envs_per_render_product_env,
            "warmup_ovrtx_steps_t0": self.warmup_ovrtx_steps_t0,
            "per_tick_ovrtx_steps": self.per_tick_ovrtx_steps,
            "factory_physics_aligned": self.factory_physics_aligned,
            "factory_render_aligned": self.factory_render_aligned,
        }


def resolve_v4_mode_config(
    render_mode: str = "factory_exact",
    *,
    num_envs: int | None = None,
    env_spacing_m: float | None = None,
    render_warmup_frames: int | None = None,
    render_every_tick: bool | None = None,
    taa_flush_renders: int | None = None,
    batch_camera_update: bool | None = None,
    reset_cameras_per_wave: bool | None = None,
    deterministic_physx: bool | None = None,
    settle_ticks: int | None = None,
    allow_rp_override: bool = False,
) -> V4RenderPhysicsConfig:
    """Resolve explicit candidate v4 preset with strict ``factory_exact`` guardrails."""
    mode = str(render_mode)
    if mode not in SUPPORTED_V4_RENDER_MODES:
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected one of {SUPPORTED_V4_RENDER_MODES}")

    raw_rp_env = os.environ.get("ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT", "")
    rp_label = raw_rp_env if raw_rp_env else "auto"

    if mode == "factory_exact":
        if raw_rp_env and raw_rp_env not in ("auto", "16") and not allow_rp_override:
            raise ValueError(
                f"ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT={raw_rp_env!r} breaks factory_exact "
                "4x4 tiled layout; unset it (or pass allow_rp_override=True explicitly)."
            )
        cfg = V4RenderPhysicsConfig(
            render_mode=mode,
            num_envs=FACTORY_EXACT_NUM_ENVS,
            env_spacing_m=FACTORY_EXACT_ENV_SPACING_M,
            render_warmup_frames=FACTORY_EXACT_WARMUP_FRAMES,
            render_every_tick=True,
            taa_flush_renders=0,
            batch_camera_update=False,
            reset_cameras_per_wave=False,
            deterministic_physx=False,
            settle_ticks=FACTORY_EXACT_SETTLE_TICKS,
            max_envs_per_render_product_env=rp_label,
        )
    elif mode == "single_env_ref":
        cfg = V4RenderPhysicsConfig(
            render_mode=mode,
            num_envs=1,
            env_spacing_m=FACTORY_EXACT_ENV_SPACING_M,
            render_warmup_frames=FACTORY_EXACT_WARMUP_FRAMES,
            render_every_tick=True,
            taa_flush_renders=0,
            batch_camera_update=False,
            reset_cameras_per_wave=False,
            deterministic_physx=False,
            settle_ticks=FACTORY_EXACT_SETTLE_TICKS,
            max_envs_per_render_product_env=rp_label,
        )
    else:
        eff_n = FACTORY_EXACT_NUM_ENVS if num_envs is None else int(num_envs)
        if eff_n not in (1, 4, 8, 16):
            raise ValueError(f"num_envs must be one of (1, 4, 8, 16), got {eff_n}")
        eff_spacing = FACTORY_EXACT_ENV_SPACING_M if env_spacing_m is None else float(env_spacing_m)
        if eff_spacing <= 0.0:
            raise ValueError(f"env_spacing_m must be > 0, got {eff_spacing}")
        eff_warm = FACTORY_EXACT_WARMUP_FRAMES if render_warmup_frames is None else max(0, int(render_warmup_frames))
        eff_every = True if render_every_tick is None else bool(render_every_tick)
        eff_flush = 0 if taa_flush_renders is None else max(0, int(taa_flush_renders))
        eff_batch = False if batch_camera_update is None else bool(batch_camera_update)
        eff_reset_cam = False if reset_cameras_per_wave is None else bool(reset_cameras_per_wave)
        eff_det = False if deterministic_physx is None else bool(deterministic_physx)
        eff_settle = FACTORY_EXACT_SETTLE_TICKS if settle_ticks is None else max(0, int(settle_ticks))
        cfg = V4RenderPhysicsConfig(
            render_mode=mode,
            num_envs=eff_n,
            env_spacing_m=eff_spacing,
            render_warmup_frames=eff_warm,
            render_every_tick=eff_every,
            taa_flush_renders=eff_flush,
            batch_camera_update=eff_batch,
            reset_cameras_per_wave=eff_reset_cam,
            deterministic_physx=eff_det,
            settle_ticks=eff_settle,
            max_envs_per_render_product_env=rp_label,
        )
    return cfg


def extract_raw_contact_evidence_from_matrices(
    matrices: Mapping[str, Any],
    net_forces: Mapping[str, Any],
    bindings: Sequence[Any],
    robot_paths: Sequence[str],
    *,
    cube_pose_local_7: Sequence[float] | np.ndarray | None = None,
    cube_vel_local_6: Sequence[float] | np.ndarray | None = None,
    q_12: Sequence[float] | np.ndarray | None = None,
    qd_12: Sequence[float] | np.ndarray | None = None,
    distractor_poses_local_7: Mapping[str, Sequence[float] | np.ndarray] | None = None,
) -> dict[str, Any]:
    """Recompute exact closure residuals from raw contact matrices without weakening tolerances.

    Matches ``bimanual_so101.core/contact_bindings.py:105-128`` identically
    (``tolerance = 1e-4 + 1e-5 * scales[source]``), identifies the worst offending binding
    (preferring ``"Cube"`` on exact ties), includes reverse robot forces (``-vector``), and
    attaches physical state + nearest distractor distances via ``capture_contact_telemetry_evidence``.
    """
    tracked = list(robot_paths) + ["Cube"]
    sums: dict[str, np.ndarray] = {p: np.zeros(3, dtype=np.float64) for p in tracked}
    scales: dict[str, float] = {p: 0.0 for p in tracked}
    partner_forces_by_source: dict[str, dict[str, np.ndarray]] = {p: {} for p in tracked}
    valid_matrices: dict[str, np.ndarray] = {}

    for b in bindings:
        if b.name not in matrices:
            continue
        arr = np.asarray(matrices[b.name], dtype=np.float64)
        expected = (1, 1, len(b.partners), 3)
        if arr.shape == (len(b.partners), 3):
            arr = arr[None, None, :, :]
        if arr.shape != expected or not np.isfinite(arr).all():
            continue
        f_mat = arr[0, 0]
        valid_matrices[b.name] = f_mat
        for partner, vec in zip(b.partners, f_mat, strict=True):
            mag = float(np.linalg.norm(vec))
            if b.source in sums:
                sums[b.source] += vec
                scales[b.source] += mag
                partner_forces_by_source[b.source][str(partner)] = vec.copy()
            if partner in sums:
                sums[partner] -= vec
                scales[partner] += mag
                partner_forces_by_source[partner][str(b.source)] = -vec.copy()

    offending: list[dict[str, Any]] = []
    all_checked: list[tuple[str, float, float, np.ndarray]] = []
    for b in bindings:
        if b.name not in net_forces or b.source not in sums:
            continue
        net_arr = np.asarray(net_forces[b.name], dtype=np.float64)
        if net_arr.shape == (3,):
            net_arr = net_arr[None, None, :]
        if net_arr.shape != (1, 1, 3) or not np.isfinite(net_arr).all():
            continue
        net_vec = net_arr[0, 0]
        residual = float(np.linalg.norm(net_vec - sums[b.source]))
        tolerance = 1e-4 + 1e-5 * scales[b.source]
        all_checked.append((str(b.source), residual, tolerance, net_vec))
        if residual > tolerance:
            offending.append(
                {
                    "binding_name": str(b.name),
                    "binding_source": str(b.source),
                    "residual_n": round(residual, 9),
                    "tolerance_n": round(tolerance, 9),
                    "excess_n": round(residual - tolerance, 9),
                }
            )

    offending.sort(key=lambda r: (r["residual_n"], 1 if r["binding_source"] == "Cube" else 0), reverse=True)
    if offending:
        top_src = offending[0]["binding_source"]
        match = next(row for row in all_checked if row[0] == top_src)
    elif all_checked:
        all_checked.sort(key=lambda r: (r[1], 1 if r[0] == "Cube" else 0), reverse=True)
        match = all_checked[0]
    else:
        return {
            "binding_source": "unknown",
            "residual_n": 0.0,
            "tolerance_n": 0.0,
            "all_offending_bindings": [],
            "solver_telemetry_note": "ov_physx_no_mjwarp_substeps",
        }

    src, res_n, tol_n, net_vec = match
    ev = capture_contact_telemetry_evidence(
        binding_source=src,
        residual_n=res_n,
        tolerance_n=tol_n,
        net_normal_force_w=net_vec,
        covered_partner_forces_w=partner_forces_by_source.get(src, {}),
        cube_pose_local_7=cube_pose_local_7,
        cube_vel_local_6=cube_vel_local_6,
        q_12=q_12,
        qd_12=qd_12,
        distractor_poses_local_7=distractor_poses_local_7,
    )
    ev["all_offending_bindings"] = offending
    ev["solver_telemetry_note"] = "ov_physx_no_mjwarp_substeps"
    return ev


def _check_wall_budget(
    wall_t0: float,
    max_wall_s: float | None,
    *,
    stage: str,
    completed_count: int,
) -> None:
    if max_wall_s is None:
        return
    elapsed = time.perf_counter() - wall_t0
    if elapsed > float(max_wall_s):
        raise WallBudgetExceededError(
            elapsed_s=elapsed,
            max_wall_s=float(max_wall_s),
            stage=stage,
            completed_count=completed_count,
        )


def _rgb_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest()


def evaluate_seeds_batched_v4(
    env: Any,
    client: Any,
    episode_specs: Sequence[Mapping[str, Any]],
    *,
    num_envs: int,
    n_obs_steps: int = 2,
    execution_horizon: int = 8,
    strict_900_steps: int = DEFAULT_STRICT_900_STEPS,
    strict_max_steps: int = DEFAULT_STRICT_MAX_STEPS,
    max_rw_steps: int | None = None,
    max_control_steps: int | None = None,
    render_every_tick: bool = True,
    taa_flush_renders: int = 0,
    flow_seed: int | None = None,
    flow_replicate: int = 0,
    noise_shape: Sequence[int] | None = None,
    hello_info: Mapping[str, Any] | None = None,
    task_prompt: str = DEFAULT_TASK_PROMPT,
    record_traces: bool = False,
    record_t0_rgb: bool = False,
    on_wave_progress: Callable[[str], None] | None = None,
    vram_guard: Any = None,
    vram_check_interval_ticks: int = 8,
    wall_t0: float | None = None,
    max_wall_s: float | None = None,
    wall_check_interval_ticks: int = 16,
    prior_completed_count: int = 0,
) -> dict[str, Any]:
    """Run ``episode_specs`` in waves of ``num_envs`` with draft safety guards integrated.

    Differences from ``evaluate_seeds_batched``:
    - Passes ONLY the real ``wave_specs`` (length ``wave_n <= num_envs``) to ``env.reset_wave``.
    - Stops any slot failing ``init_guard_failure`` / ``tracker.lane_done`` BEFORE ``tick=0``.
    - Calls ``build_safe_wave_commands(..., home_12=FOLDED_HOME_12)`` every tick so inactive
      and trailing padded slots NEVER receive ``np.zeros(12)``.
    - Propagates ``ContactTelemetryInvalidError`` immediately without converting to policy fail.
    - Enforces optional ``max_wall_s`` via ``WallBudgetExceededError``.
    """
    n = int(num_envs)
    if n not in (1, 4, 8, 16):
        raise ValueError(f"num_envs must be one of (1, 4, 8, 16), got {num_envs}")
    if not episode_specs:
        return {"results": [], "wall_clock_s": 0.0, "batch_infer_calls": 0, "infer_ms_mean": None}

    if max_rw_steps is not None:
        eff_max_rw_steps = int(max_rw_steps)
    elif max_control_steps is not None:
        eff_max_rw_steps = int(max_control_steps)
    else:
        eff_max_rw_steps = int(DEFAULT_MAX_RW_STEPS)

    eff_strict_900 = int(strict_900_steps)
    eff_strict_max = int(strict_max_steps)
    n_obs = max(1, int(n_obs_steps))
    h_exec = max(1, int(execution_horizon))

    noise_cfg = resolve_eval_noise_config(
        hello_info,
        flow_seed=flow_seed,
        flow_replicate=flow_replicate,
        noise_shape_override=noise_shape,
    )
    use_client_noise = bool(noise_cfg["synthesize_noise"] and noise_cfg["noise_shape"] is not None)
    eff_noise_shape = tuple(noise_cfg["noise_shape"]) if noise_cfg["noise_shape"] is not None else None
    client_takes_noise = _client_accepts_noise(client)
    supports_need_cam, supports_flush = _step_fn_kwargs_supported(env.step_control_tick)

    t_all0 = time.perf_counter()
    eff_wall_t0 = t_all0 if wall_t0 is None else float(wall_t0)
    vram_interval = max(1, int(vram_check_interval_ticks))
    wall_interval = max(1, int(wall_check_interval_ticks))

    results: list[dict[str, Any]] = []
    batch_infer_calls = 0
    infer_ms_all: list[float] = []
    gen_id = 0
    epoch_counter = 0

    for w_start in range(0, len(episode_specs), n):
        w_idx = w_start // n
        _check_wall_budget(
            eff_wall_t0,
            max_wall_s,
            stage=f"n{n}_wave{w_idx}_pre_reset",
            completed_count=prior_completed_count + len(results),
        )
        if vram_guard is not None:
            vram_guard.check_now(f"n{n}_wave{w_idx}_pre_reset")

        wave_specs = list(episode_specs[w_start : w_start + n])
        wave_n = len(wave_specs)
        # Pass ONLY the real wave_specs so env configures trailing padded slots cleanly as folded_home_v1.
        init_obs = env.reset_wave(wave_specs)

        if vram_guard is not None:
            vram_guard.check_now(f"n{n}_wave{w_idx}_post_reset")

        slots: list[EnvSlotState] = []
        t0_imgs_by_slot: dict[int, dict[str, np.ndarray]] = {}
        for s_i in range(wave_n):
            sp = wave_specs[s_i]
            epoch_counter += 1
            ob = init_obs[s_i]
            env_tracker = ob.get("tracker")
            tracker = (
                env_tracker
                if isinstance(env_tracker, DualEvalTracker)
                else DualEvalTracker(
                    strict_900_steps=eff_strict_900,
                    strict_max_steps=eff_strict_max,
                    max_rw_steps=eff_max_rw_steps,
                )
            )
            init_g_fail = ob.get("init_guard_failure")
            init_g_det = ob.get("init_guard_detail")
            if init_g_fail is not None and not tracker.lane_done:
                tracker.record_substep(
                    ob.get("evaluator"),
                    ob.get("relaxed_evaluator"),
                    control_tick=0,
                    frame=None,
                    guard_failure=str(init_g_fail),
                    guard_detail=init_g_det,
                )
            slot_active = not bool(tracker.lane_done)
            st = EnvSlotState(
                slot_idx=s_i,
                seed=int(sp["seed"]),
                split_name=str(sp.get("split_name", "eval")),
                randomized=bool(sp.get("randomized", False)),
                reset_epoch=epoch_counter,
                n_obs_steps=n_obs,
                active=slot_active,
                prev_cmd_12=np.asarray(ob["q_12"], dtype=np.float32).reshape(12).copy(),
                last_rendered_tick=0,
                render_calls=1,
                rendered_ticks=[0],
                evaluator=ob.get("evaluator"),
                relaxed_evaluator=ob.get("relaxed_evaluator"),
                tracker=tracker,
                pose_meta=dict(sp.get("pose_meta") or {}),
                t_start=time.perf_counter(),
            )
            if record_t0_rgb and ob.get("images"):
                t0_imgs_by_slot[s_i] = {
                    c: np.ascontiguousarray(ob["images"][c], dtype=np.uint8).copy()
                    for c in M16_CAMERA_KEYS
                    if c in ob["images"]
                }
            slots.append(st)

        # Call reset_batch ONLY at wave boundaries and ONLY when at least one slot is active.
        initial_active = [st for st in slots if st.active]
        if initial_active:
            client.reset_batch(
                episode_ids=[st.seed for st in initial_active],
                reset_epochs=[st.reset_epoch for st in initial_active],
                task_prompt=task_prompt,
            )

        last_obs: list[dict[str, Any]] = [init_obs[s_i] for s_i in range(wave_n)]
        t_wave0 = time.perf_counter()

        for tick in range(eff_max_rw_steps):
            active_slots = [st for st in slots if st.active]
            if not active_slots:
                break
            if tick % wall_interval == 0:
                _check_wall_budget(
                    eff_wall_t0,
                    max_wall_s,
                    stage=f"n{n}_wave{w_idx}_tick{tick}",
                    completed_count=prior_completed_count + len(results),
                )

            need_infer: list[EnvSlotState] = []
            for st in active_slots:
                nr, plan_infer, _fl = resolve_tick_render_plan(
                    tick,
                    exec_h=h_exec,
                    n_obs_steps=n_obs,
                    render_every_tick=render_every_tick,
                    last_rendered_tick=st.last_rendered_tick,
                    taa_flush_renders=taa_flush_renders,
                )
                ob = last_obs[st.slot_idx]
                q_12 = np.asarray(ob["q_12"], dtype=np.float32).reshape(12)
                qd_12 = np.asarray(ob["qd_12"], dtype=np.float32).reshape(12)
                obs_36 = np.concatenate((q_12, qd_12, st.prev_cmd_12)).astype(np.float32)
                has_cur_imgs = bool(ob.get("images"))

                if not st.action_queue:
                    if not has_cur_imgs:
                        raise RuntimeError(
                            f"Slot {st.slot_idx} (seed={st.seed}) needs inference at tick={tick} "
                            "without rendered images"
                        )
                    st.push_obs(q_12, obs_36, ob["images"])
                    if st.prev_q is None or st.prev_obs36 is None or st.prev_imgs is None:
                        st.snapshot_prev(q_12, obs_36, ob["images"])
                    need_infer.append(st)
                elif has_cur_imgs and nr and not plan_infer:
                    st.push_obs(q_12, obs_36, ob["images"])
                    st.snapshot_prev(q_12, obs_36, ob["images"])

            if vram_guard is not None and (tick % vram_interval == 0 or need_infer):
                vram_guard.check_now(f"n{n}_wave{w_idx}_tick{tick}")

            if need_infer:
                if n_obs == 2:
                    q_batch = np.stack(
                        [
                            np.stack([st.prev_q, np.asarray(last_obs[st.slot_idx]["q_12"], dtype=np.float32)], axis=0)
                            for st in need_infer
                        ],
                        axis=0,
                    )
                    obs36_batch = np.stack(
                        [np.stack([st.prev_obs36, st.obs36_hist[-1]], axis=0) for st in need_infer],
                        axis=0,
                    )
                    img_batch = {
                        c: np.stack(
                            [
                                np.stack(
                                    [
                                        st.prev_imgs[c],
                                        np.ascontiguousarray(last_obs[st.slot_idx]["images"][c], dtype=np.uint8),
                                    ],
                                    axis=0,
                                )
                                for st in need_infer
                            ],
                            axis=0,
                        )
                        for c in M16_CAMERA_KEYS
                    }
                elif n_obs > 2:
                    q_batch = np.stack([np.stack(list(st.q_hist), axis=0) for st in need_infer], axis=0)
                    obs36_batch = np.stack([np.stack(list(st.obs36_hist), axis=0) for st in need_infer], axis=0)
                    img_batch = {
                        c: np.stack([np.stack(list(st.img_hist[c]), axis=0) for st in need_infer], axis=0)
                        for c in M16_CAMERA_KEYS
                    }
                else:
                    q_batch = np.stack([st.q_hist[-1] for st in need_infer], axis=0)
                    obs36_batch = np.stack([st.obs36_hist[-1] for st in need_infer], axis=0)
                    img_batch = {
                        c: np.stack([st.img_hist[c][-1] for st in need_infer], axis=0) for c in M16_CAMERA_KEYS
                    }

                noise_batch: np.ndarray | None = None
                if use_client_noise and eff_noise_shape is not None:
                    noise_batch = np.concatenate(
                        [
                            synthesize_deterministic_noise(
                                flow_seed=int(noise_cfg["flow_seed"]),
                                case_id=f"ep_{st.seed}",
                                replicate=int(noise_cfg["flow_replicate"]),
                                control_tick=st.steps_done,
                                noise_shape=eff_noise_shape,
                            )
                            for st in need_infer
                        ],
                        axis=0,
                    )

                step_kwargs: dict[str, Any] = {
                    "episode_ids": [st.seed for st in need_infer],
                    "reset_epochs": [st.reset_epoch for st in need_infer],
                    "control_ticks": [st.steps_done for st in need_infer],
                    "generation_id": gen_id,
                    "q_measured_12": q_batch,
                    "obs_deployable_36d": obs36_batch,
                    "images": img_batch,
                    "task_prompt": task_prompt,
                }
                if noise_batch is not None and client_takes_noise:
                    step_kwargs["noise"] = noise_batch

                resp = client.step_obs_batch(**step_kwargs)
                if vram_guard is not None:
                    vram_guard.check_now(f"n{n}_wave{w_idx}_post_infer_tick{tick}")
                gen_id += 1
                batch_infer_calls += 1
                infer_ms_all.append(float(resp.get("infer_ms", 0.0)))
                chunks = np.asarray(resp["action_chunks"], dtype=np.float64)
                for bi, st in enumerate(need_infer):
                    st.infer_calls += 1
                    for step_k in range(min(h_exec, int(chunks.shape[1]))):
                        st.action_queue.append(chunks[bi, step_k].reshape(12).copy())
                    ob_cur = last_obs[st.slot_idx]
                    st.snapshot_prev(
                        np.asarray(ob_cur["q_12"], dtype=np.float32),
                        st.obs36_hist[-1],
                        ob_cur["images"],
                    )

            # Build safe held/home commands (never np.zeros(12) for inactive or padded lanes).
            cmds_12, active_mask, _unexpected_empty = build_safe_wave_commands(
                slots,
                num_envs=n,
                home_12=FOLDED_HOME_12,
            )

            need_cam_mask = [False] * n
            flush_by_slot: dict[int, int] = {}
            next_tick = tick + 1
            for st in active_slots:
                if next_tick < eff_max_rw_steps:
                    next_render, next_infer, next_flush = resolve_tick_render_plan(
                        next_tick,
                        exec_h=h_exec,
                        n_obs_steps=n_obs,
                        render_every_tick=render_every_tick,
                        last_rendered_tick=st.last_rendered_tick,
                        taa_flush_renders=taa_flush_renders,
                    )
                    if not st.action_queue and not next_render:
                        skipped = (
                            (next_tick - st.last_rendered_tick - 1)
                            if st.last_rendered_tick is not None
                            else next_tick
                        )
                        next_flush = max(0, int(taa_flush_renders)) if skipped > 0 else 0
                        next_render = True
                    elif not st.action_queue and next_render and not next_infer:
                        pass
                    if next_render:
                        need_cam_mask[st.slot_idx] = True
                        flush_by_slot[st.slot_idx] = next_flush

            wave_flush = max(flush_by_slot.values(), default=0) if any(need_cam_mask) else 0
            env_kwargs: dict[str, Any] = {}
            if supports_need_cam:
                env_kwargs["need_cam_mask"] = need_cam_mask
            if supports_flush:
                env_kwargs["flush_renders"] = wave_flush
            step_obs = env.step_control_tick(cmds_12, active_mask, **env_kwargs)

            for st in active_slots:
                ob = step_obs[st.slot_idx]
                last_obs[st.slot_idx] = ob
                st.steps_done += 1
                if record_traces:
                    st.q_trace.append(np.asarray(ob["q_12"], dtype=np.float64).reshape(12).copy())
                if need_cam_mask[st.slot_idx]:
                    planned_flush = flush_by_slot.get(st.slot_idx, 0)
                    st.last_rendered_tick = next_tick
                    st.render_calls += 1
                    st.flush_render_calls += planned_flush
                    st.rendered_ticks.append(next_tick)
                    st.flush_history.append((next_tick, planned_flush))

                if not ob.get("substep_tracker_updated", False):
                    st.tracker.record_substep(
                        st.evaluator,
                        st.relaxed_evaluator,
                        control_tick=tick,
                        frame=None,
                        camera_clip=bool(ob.get("camera_clip", False)),
                        distractor_contact=ob.get("distractor_contact"),
                        guard_failure=ob.get("guard_failure"),
                        guard_detail=ob.get("guard_detail"),
                    )
                if st.tracker.record_tick_complete(st.evaluator, st.relaxed_evaluator, steps_done=st.steps_done):
                    st.active = False

        wave_wall_s = time.perf_counter() - t_wave0
        for st in slots:
            verdict = st.tracker.finalize(st.evaluator, st.relaxed_evaluator)
            st.strict_passed = verdict["strict_passed"]
            st.relaxed_passed = verdict["real_world_passed"]
            st.retreat_bonus = verdict["retreat_bonus"]
            st.strict_failure = verdict["strict_failure"]
            st.relaxed_failure = verdict["relaxed_failure"]
            st.guard_failure = verdict["guard_failure"]
            st.distractor_contact = verdict["distractor_contact"]
            st.rw_reason = verdict["rw_reason"]
            st.strict_control_steps = verdict["strict_control_steps"]
            st.rw_control_steps = verdict["rw_control_steps"]
            rec: dict[str, Any] = {
                "split": st.split_name,
                "randomized": st.randomized,
                "seed": st.seed,
                "reset_epoch": st.reset_epoch,
                "cube_pose_delta": st.pose_meta,
                **verdict,
                "infer_calls": st.infer_calls,
                "render_calls": st.render_calls,
                "flush_render_calls": st.flush_render_calls,
                "rendered_ticks": list(st.rendered_ticks),
                "flush_history": list(st.flush_history),
                "wall_clock_s": round(wave_wall_s / max(1, wave_n), 2),
                "wave_wall_clock_s": round(wave_wall_s, 3),
                "substeps_per_tick": M16_DECIMATION,
            }
            if record_traces:
                rec["q_trace"] = np.asarray(st.q_trace, dtype=np.float64) if st.q_trace else np.zeros((0, 12))
            if record_t0_rgb and st.slot_idx in t0_imgs_by_slot:
                rec["t0_images"] = t0_imgs_by_slot[st.slot_idx]
            results.append(rec)

        if vram_guard is not None:
            vram_guard.check_now(f"n{n}_wave{w_idx}_post_wave")
        if on_wave_progress is not None:
            on_wave_progress(
                f"wave {w_idx + 1}: done={len(results)}/{len(episode_specs)} wave_wall={wave_wall_s:.1f}s"
            )

    peak_vram: float | None = None
    if vram_guard is not None:
        rep = vram_guard.report()
        peak_vram = rep.get("peak_total_vram_mib")
    return {
        "eval_semantics_version": EVAL_SEMANTICS_VERSION,
        "num_envs": n,
        "results": results,
        "wall_clock_s": round(time.perf_counter() - t_all0, 3),
        "batch_infer_calls": batch_infer_calls,
        "infer_ms_mean": round(float(np.mean(infer_ms_all)), 2) if infer_ms_all else None,
        "peak_total_vram_mib": peak_vram,
    }


def compare_reproducible_outcomes(
    ref_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    *,
    ref_label: str = "run_0",
    cand_label: str = "run_1",
    max_outcome_flips: int = 0,
) -> dict[str, Any]:
    """Compare two evaluation runs cleanly separating task outcomes from pixel noise.

    - Layer 1 (``task_outcome_reproducibility``): primary trustworthiness check across
      ``ST900``, ``ST1050``, ``RW1650``, ``retreat_bonus``, ``guard_failure``,
      ``distractor_contact``, and stage funnel deltas.
    - Layer 2 (``trajectory_and_timing_dispersion``): non-blocking diagnostic dispersion.
    - Layer 3 (``pixel_stochasticity_floor``): non-blocking RTPT pixel noise floor
      (``pixel_exactness_required=False``).
    """
    ref_by_seed = {int(r["seed"]): r for r in ref_records}
    cand_by_seed = {int(r["seed"]): r for r in cand_records}
    common_seeds = sorted(set(ref_by_seed) & set(cand_by_seed))

    n = len(common_seeds)
    strict_1050_matches = 0
    strict_900_matches = 0
    rw_1650_matches = 0
    retreat_matches = 0
    guard_matches = 0
    dist_matches = 0
    strict_flips = 0
    rw_flips = 0

    max_q_diff_all: float | None = None
    max_strict_step_delta = 0
    max_rw_step_delta = 0

    px_means: list[float] = []
    px_max_all = 0
    px_sha_matches = 0
    px_pairs = 0
    per_cam_means: dict[str, list[float]] = {c: [] for c in M16_CAMERA_KEYS}

    per_seed_rows: list[dict[str, Any]] = []
    for seed in common_seeds:
        rr = ref_by_seed[seed]
        cc = cand_by_seed[seed]
        s_match = bool(rr.get("strict_passed", False)) == bool(cc.get("strict_passed", False))
        s900_match = bool(rr.get("strict900_crosscheck_passed", False)) == bool(
            cc.get("strict900_crosscheck_passed", False)
        )
        rw_match = bool(rr.get("real_world_passed", False)) == bool(cc.get("real_world_passed", False))
        ret_match = bool(rr.get("retreat_bonus", False)) == bool(cc.get("retreat_bonus", False))
        g_match = rr.get("guard_failure") == cc.get("guard_failure")
        d_match = rr.get("distractor_contact") == cc.get("distractor_contact")

        strict_1050_matches += int(s_match)
        strict_900_matches += int(s900_match)
        rw_1650_matches += int(rw_match)
        retreat_matches += int(ret_match)
        guard_matches += int(g_match)
        dist_matches += int(d_match)
        strict_flips += int(not s_match)
        rw_flips += int(not rw_match)

        st_step_d = abs(int(cc.get("strict_control_steps", 0)) - int(rr.get("strict_control_steps", 0)))
        rw_step_d = abs(int(cc.get("rw_control_steps", 0)) - int(rr.get("rw_control_steps", 0)))
        max_strict_step_delta = max(max_strict_step_delta, st_step_d)
        max_rw_step_delta = max(max_rw_step_delta, rw_step_d)

        q_diff: float | None = None
        if "q_trace" in rr and "q_trace" in cc:
            t1 = np.asarray(rr["q_trace"], dtype=np.float64)
            t2 = np.asarray(cc["q_trace"], dtype=np.float64)
            min_t = min(t1.shape[0], t2.shape[0])
            if min_t > 0:
                q_diff = float(np.max(np.abs(t1[:min_t] - t2[:min_t])))
                max_q_diff_all = q_diff if max_q_diff_all is None else max(max_q_diff_all, q_diff)

        cam_rgb_diag: dict[str, dict[str, Any]] = {}
        r_imgs = rr.get("t0_images")
        c_imgs = cc.get("t0_images")
        if isinstance(r_imgs, Mapping) and isinstance(c_imgs, Mapping):
            for cam in M16_CAMERA_KEYS:
                if cam not in r_imgs or cam not in c_imgs:
                    continue
                a = np.asarray(r_imgs[cam], dtype=np.uint8)
                b = np.asarray(c_imgs[cam], dtype=np.uint8)
                if a.shape != b.shape:
                    continue
                diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
                mean_px = float(np.mean(diff))
                max_px = int(np.max(diff))
                sha_eq = _rgb_sha256(a) == _rgb_sha256(b)
                px_means.append(mean_px)
                per_cam_means[cam].append(mean_px)
                px_max_all = max(px_max_all, max_px)
                px_sha_matches += int(sha_eq)
                px_pairs += 1
                cam_rgb_diag[cam] = {
                    "mean_abs_px": round(mean_px, 4),
                    "max_abs_px": max_px,
                    "sha256_match": sha_eq,
                }

        per_seed_rows.append(
            {
                "seed": seed,
                "split": rr.get("split"),
                "strict_passed_match": s_match,
                "strict900_match": s900_match,
                "rw_passed_match": rw_match,
                "retreat_bonus_match": ret_match,
                "guard_match": g_match,
                "distractor_match": d_match,
                f"{ref_label}_strict_passed": bool(rr.get("strict_passed", False)),
                f"{cand_label}_strict_passed": bool(cc.get("strict_passed", False)),
                f"{ref_label}_rw_passed": bool(rr.get("real_world_passed", False)),
                f"{cand_label}_rw_passed": bool(cc.get("real_world_passed", False)),
                f"{ref_label}_strict_failure": rr.get("strict_failure"),
                f"{cand_label}_strict_failure": cc.get("strict_failure"),
                f"{ref_label}_guard_failure": rr.get("guard_failure"),
                f"{cand_label}_guard_failure": cc.get("guard_failure"),
                "strict_steps_abs_delta": st_step_d,
                "rw_steps_abs_delta": rw_step_d,
                "max_q_diff_rad": round(q_diff, 7) if q_diff is not None else None,
                "t0_rgb_diag": cam_rgb_diag if cam_rgb_diag else None,
            }
        )

    ref_common = [ref_by_seed[s] for s in common_seeds]
    cand_common = [cand_by_seed[s] for s in common_seeds]
    ref_sum = summarize_split_results(ref_common) if n else summarize_split_results(())
    cand_sum = summarize_split_results(cand_common) if n else summarize_split_results(())

    strict_rate_delta = (
        round((cand_sum["strict_1050_success"] - ref_sum["strict_1050_success"]) / n, 6) if n else 0.0
    )
    rw_rate_delta = round((cand_sum["rw_success"] - ref_sum["rw_success"]) / n, 6) if n else 0.0

    stage_funnel_deltas = {
        "strict": {
            k: int(cand_sum["strict_stage_counts"].get(k, 0)) - int(ref_sum["strict_stage_counts"].get(k, 0))
            for k in REPRO_STAGE_KEYS
        },
        "rw": {
            k: int(cand_sum["rw_stage_counts"].get(k, 0)) - int(ref_sum["rw_stage_counts"].get(k, 0))
            for k in REPRO_STAGE_KEYS
        },
    }

    outcome_reproducible = bool(
        n > 0
        and strict_flips <= int(max_outcome_flips)
        and rw_flips <= int(max_outcome_flips)
        and guard_matches == n
        and dist_matches == n
    )

    return {
        "ref_label": str(ref_label),
        "cand_label": str(cand_label),
        "task_outcome_reproducibility": {
            "seeds_compared": n,
            "strict_1050_match_count": strict_1050_matches,
            "strict_900_match_count": strict_900_matches,
            "rw_1650_match_count": rw_1650_matches,
            "retreat_bonus_match_count": retreat_matches,
            "guard_match_count": guard_matches,
            "distractor_match_count": dist_matches,
            "strict_flip_count": strict_flips,
            "rw_flip_count": rw_flips,
            "max_outcome_flips_allowed": int(max_outcome_flips),
            "strict_rate_delta": strict_rate_delta,
            "rw_rate_delta": rw_rate_delta,
            "stage_funnel_deltas": stage_funnel_deltas,
            "outcome_reproducible": outcome_reproducible,
        },
        "trajectory_and_timing_dispersion": {
            "non_blocking": True,
            "max_q_diff_rad": round(max_q_diff_all, 7) if max_q_diff_all is not None else None,
            "max_abs_strict_steps_delta": max_strict_step_delta,
            "max_abs_rw_steps_delta": max_rw_step_delta,
        },
        "pixel_stochasticity_floor": {
            "pixel_exactness_required": False,
            "non_blocking": True,
            "note": (
                "OVRTX RealTimePathTracing exhibits ~0.30-0.40 px mean absolute stochastic Monte Carlo / "
                "denoiser variance even under ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT=1 (RP1). "
                "Pixel variance is logged strictly as a diagnostic floor and never conflated with "
                "task outcome reproducibility."
            ),
            "camera_pairs_compared": px_pairs,
            "sha256_match_count": px_sha_matches,
            "mean_abs_px": round(float(np.mean(px_means)), 4) if px_means else None,
            "max_abs_px": int(px_max_all) if px_pairs else None,
            "per_camera_mean_abs_px": {
                cam: round(float(np.mean(vals)), 4) for cam, vals in per_cam_means.items() if vals
            },
        },
        "per_seed": per_seed_rows,
    }


def strip_record_arrays(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable shallow copy omitting raw ``q_trace`` and ``t0_images`` arrays."""
    return {k: v for k, v in rec.items() if k not in ("q_trace", "t0_images")}


__all__ = [
    "FACTORY_EXACT_ENV_SPACING_M",
    "FACTORY_EXACT_NUM_ENVS",
    "FACTORY_EXACT_SETTLE_TICKS",
    "FACTORY_EXACT_WARMUP_FRAMES",
    "FOLDED_HOME_12",
    "SUPPORTED_V4_RENDER_MODES",
    "ContactTelemetryInvalidError",
    "V4RenderPhysicsConfig",
    "WallBudgetExceededError",
    "compare_reproducible_outcomes",
    "decode_contacts_with_raw_evidence",
    "evaluate_seeds_batched_v4",
    "extract_raw_contact_evidence_from_matrices",
    "resolve_safe_step_targets_and_prestep_guards",
    "resolve_v4_mode_config",
    "revert_computed_vs_applied_failures",
    "run_checked_reset_settle_substeps",
    "strip_record_arrays",
    "summarize_split_results",
]
