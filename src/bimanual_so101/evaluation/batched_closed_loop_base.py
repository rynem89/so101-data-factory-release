"""Batched closed-loop ``N=1/4/8/16`` PolicyWire evaluator with strict per-env isolation.

Every env slot ``e in [0, N)`` maintains its own:
- episode seed & monotonically increasing ``reset_epoch``
- exact consecutive stride-1 ``[obs(t-1), obs(t)]`` history (and ``deque(maxlen=n_obs_steps)``)
- action chunk queue & ``prev_cmd_12``
- ``DualEvalTracker`` freezing strict (ST900/ST1050) without terminating safe RW1650 lanes
- unchanged ``HomePoseTaskEvaluator`` (strict) and ``RealWorldTaskEvaluator`` (RW) instances

Only active slots whose action queues are empty are sent in ``PolicyWireClient.step_obs_batch``.
Finished slots are marked inactive immediately and NEVER pollute continuing slots in the
same wave. ``client.reset_batch(...)`` is called ONLY at wave boundaries because
``serve_lerobot_policy.py:1818`` clears all server caches on every ``reset_batch`` call.
"""

from __future__ import annotations

import inspect
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import DEFAULT_TASK_PROMPT, M16_CAMERA_KEYS, M16_DECIMATION

from .eval_semantics import (
    DEFAULT_MAX_RW_STEPS,
    DEFAULT_STRICT_900_STEPS,
    DEFAULT_STRICT_MAX_STEPS,
    EVAL_SEMANTICS_VERSION,
    DualEvalTracker,
    extract_stage_flags,
    resolve_eval_noise_config,
    resolve_tick_render_plan,
    synthesize_deterministic_noise,
)


@dataclass
class EnvSlotState:
    """Isolated per-environment rollout state inside one evaluation wave."""

    slot_idx: int
    seed: int
    split_name: str
    randomized: bool
    reset_epoch: int
    n_obs_steps: int
    active: bool = True
    steps_done: int = 0
    action_queue: deque[np.ndarray] = field(default_factory=deque)
    q_hist: deque[np.ndarray] = field(default_factory=deque)
    obs36_hist: deque[np.ndarray] = field(default_factory=deque)
    img_hist: dict[str, deque[np.ndarray]] = field(default_factory=dict)
    prev_q: np.ndarray | None = None
    prev_obs36: np.ndarray | None = None
    prev_imgs: dict[str, np.ndarray] | None = None
    prev_cmd_12: np.ndarray | None = None
    last_rendered_tick: int | None = None
    render_calls: int = 0
    flush_render_calls: int = 0
    rendered_ticks: list[int] = field(default_factory=list)
    flush_history: list[tuple[int, int]] = field(default_factory=list)
    evaluator: Any = None
    relaxed_evaluator: Any = None
    tracker: DualEvalTracker = field(default_factory=DualEvalTracker)
    pose_meta: dict[str, float] = field(default_factory=dict)
    t_start: float = 0.0
    infer_calls: int = 0
    q_trace: list[np.ndarray] = field(default_factory=list)
    strict_failure: str | None = None
    relaxed_failure: str | None = None
    guard_failure: str | None = None
    distractor_contact: str | None = None
    strict_passed: bool = False
    relaxed_passed: bool = False
    retreat_bonus: bool = False
    rw_reason: str = "timeout"
    strict_control_steps: int = 0
    rw_control_steps: int = 0

    def __post_init__(self) -> None:
        self.q_hist = deque(maxlen=max(1, int(self.n_obs_steps)))
        self.obs36_hist = deque(maxlen=max(1, int(self.n_obs_steps)))
        self.img_hist = {c: deque(maxlen=max(1, int(self.n_obs_steps))) for c in M16_CAMERA_KEYS}

    def push_obs(self, q_12: np.ndarray, obs_36: np.ndarray, images: Mapping[str, np.ndarray]) -> None:
        qf = np.asarray(q_12, dtype=np.float32).reshape(12).copy()
        of = np.asarray(obs_36, dtype=np.float32).reshape(36).copy()
        # Pad from current obs on t=0 so every slot always has n_obs_steps clean entries.
        if not self.q_hist:
            for _ in range(self.q_hist.maxlen or 1):
                self.q_hist.append(qf.copy())
                self.obs36_hist.append(of.copy())
                for c in M16_CAMERA_KEYS:
                    self.img_hist[c].append(np.ascontiguousarray(images[c], dtype=np.uint8).copy())
        else:
            self.q_hist.append(qf)
            self.obs36_hist.append(of)
            for c in M16_CAMERA_KEYS:
                self.img_hist[c].append(np.ascontiguousarray(images[c], dtype=np.uint8).copy())

    def snapshot_prev(self, q_12: np.ndarray, obs_36: np.ndarray, images: Mapping[str, np.ndarray]) -> None:
        self.prev_q = np.asarray(q_12, dtype=np.float32).reshape(12).copy()
        self.prev_obs36 = np.asarray(obs_36, dtype=np.float32).reshape(36).copy()
        self.prev_imgs = {c: np.ascontiguousarray(images[c], dtype=np.uint8).copy() for c in M16_CAMERA_KEYS}


def _extract_stage_flags(ev: Any) -> dict[str, bool]:
    return extract_stage_flags(ev)


def summarize_split_results(per_seed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize nominal or random split metrics under dual ST900/ST1050/RW1650 semantics."""
    n = len(per_seed)
    stage_keys = (
        "pickup",
        "left_breakaway",
        "lift",
        "left_lift",
        "donor_presented",
        "handover",
        "dual_support",
        "basket_placed",
        "basket_settled",
        "home_retreat",
        "retreat_bonus",
        "success",
    )
    strict_stages = {k: sum(1 for r in per_seed if r["strict_stages"].get(k, False)) for k in stage_keys}
    rw_stages = {k: sum(1 for r in per_seed if r["rw_stages"].get(k, False)) for k in stage_keys}
    fail_counts: dict[str, int] = {}
    rw_reason_counts: dict[str, int] = {}
    for r in per_seed:
        fk = str(r["strict_failure"] or ("success" if r["strict_passed"] else "timeout"))
        fail_counts[fk] = fail_counts.get(fk, 0) + 1
        rk = str(r.get("rw_reason", "timeout"))
        rw_reason_counts[rk] = rw_reason_counts.get(rk, 0) + 1
    total_wall = float(sum(float(r["wall_clock_s"]) for r in per_seed))
    return {
        "eval_semantics_version": EVAL_SEMANTICS_VERSION,
        "episodes": n,
        "strict_1050_success": sum(1 for r in per_seed if r["strict_passed"]),
        "strict_900_crosscheck_success": sum(1 for r in per_seed if r["strict900_crosscheck_passed"]),
        "rw_success": sum(1 for r in per_seed if r.get("real_world_passed", False)),
        "rw_retreat_bonus_success": sum(1 for r in per_seed if r.get("retreat_bonus", False)),
        "guard_failure_count": sum(1 for r in per_seed if r.get("guard_failure") is not None),
        "distractor_contact_count": sum(1 for r in per_seed if r.get("distractor_contact") is not None),
        "strict_stage_counts": strict_stages,
        "rw_stage_counts": rw_stages,
        "strict_failure_counts": fail_counts,
        "rw_reason_counts": rw_reason_counts,
        "mean_control_steps": round(float(np.mean([r["control_steps"] for r in per_seed])), 1) if n else 0.0,
        "sum_episode_wall_s": round(total_wall, 2),
    }


def _step_fn_kwargs_supported(step_fn: Any) -> tuple[bool, bool]:
    """Return ``(supports_need_cam_mask, supports_flush_renders)`` for ``env.step_control_tick``."""
    try:
        sig = inspect.signature(step_fn)
    except (TypeError, ValueError):
        return True, False
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return True, True
    names = set(sig.parameters.keys())
    return ("need_cam_mask" in names), ("flush_renders" in names)


def _client_accepts_noise(client: Any) -> bool:
    fn = getattr(client, "step_obs_batch", None)
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(name == "noise" or p.kind == inspect.Parameter.VAR_KEYWORD for name, p in sig.parameters.items())


def evaluate_seeds_batched(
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
    render_every_tick: bool = False,
    taa_flush_renders: int = 2,
    flow_seed: int | None = None,
    flow_replicate: int = 0,
    noise_shape: Sequence[int] | None = None,
    hello_info: Mapping[str, Any] | None = None,
    task_prompt: str = DEFAULT_TASK_PROMPT,
    record_traces: bool = False,
    on_wave_progress: Callable[[str], None] | None = None,
    vram_guard: Any = None,
    vram_check_interval_ticks: int = 8,
) -> dict[str, Any]:
    """Run ``episode_specs`` in waves of ``num_envs`` with strict per-slot isolation.

    Expected ``env`` duck-typed interface (implemented by both CPU fakes and
    ``_OVPhysXBatchedEvalEnv``):
      - ``reset_wave(slot_specs) -> list[dict]`` returning per-slot ``q_12``, ``qd_12``,
        ``images`` (dict of HxWx3 uint8), ``evaluator``, ``relaxed_evaluator``, and
        optionally ``tracker`` (``DualEvalTracker`` managed by the env).
      - ``step_control_tick(cmds_12_by_slot, active_mask, *, need_cam_mask=..., flush_renders=...)``
        advancing ``M16_DECIMATION`` physics ticks for active slots only and returning
        updated ``q_12``, ``qd_12``, ``images`` (plus optional ``camera_clip``,
        ``distractor_contact``, ``guard_failure``, ``guard_detail``, or
        ``substep_tracker_updated=True`` when the env already invoked
        ``tracker.record_substep``).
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
    results: list[dict[str, Any]] = []
    batch_infer_calls = 0
    infer_ms_all: list[float] = []
    gen_id = 0
    epoch_counter = 0

    vram_interval = max(1, int(vram_check_interval_ticks))
    for w_start in range(0, len(episode_specs), n):
        w_idx = w_start // n
        if vram_guard is not None:
            vram_guard.check_now(f"n{n}_wave{w_idx}_pre_reset")
        wave_specs = list(episode_specs[w_start : w_start + n])
        wave_n = len(wave_specs)
        # Pad inactive trailing slots cleanly if final wave < num_envs.
        padded_specs = list(wave_specs) + [wave_specs[-1]] * (n - wave_n)
        init_obs = env.reset_wave(padded_specs)
        if vram_guard is not None:
            vram_guard.check_now(f"n{n}_wave{w_idx}_post_reset")

        slots: list[EnvSlotState] = []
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
            st = EnvSlotState(
                slot_idx=s_i,
                seed=int(sp["seed"]),
                split_name=str(sp.get("split_name", "eval")),
                randomized=bool(sp.get("randomized", False)),
                reset_epoch=epoch_counter,
                n_obs_steps=n_obs,
                active=True,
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
            slots.append(st)

        # Call reset_batch ONLY at the wave boundary: serve_lerobot_policy.py:1818
        # clears ALL server caches (diffusion observation queues, ACT lane ensemblers,
        # processor caches) on every reset_batch call, so mid-wave calls would corrupt
        # continuing lanes.
        client.reset_batch(
            episode_ids=[st.seed for st in slots],
            reset_epochs=[st.reset_epoch for st in slots],
            task_prompt=task_prompt,
        )

        last_obs: list[dict[str, Any]] = [init_obs[s_i] for s_i in range(wave_n)]
        t_wave0 = time.perf_counter()

        for tick in range(eff_max_rw_steps):
            active_slots = [st for st in slots if st.active]
            if not active_slots:
                break

            need_infer: list[EnvSlotState] = []
            for st in active_slots:
                _nr, plan_infer, _fl = resolve_tick_render_plan(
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
                elif has_cur_imgs and _nr and not plan_infer:
                    # Capture exact stride-1 predecessor frame obs(t-1) (e.g. t = 7, 15, 23, ...).
                    st.push_obs(q_12, obs_36, ob["images"])
                    st.snapshot_prev(q_12, obs_36, ob["images"])

            # Refresh ONLY active slots whose action queues are empty (zero cross-lane bleed).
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
                    # Keep obs(t) as prev in case next tick is consecutive (exec_h == 1 or short chunk).
                    ob_cur = last_obs[st.slot_idx]
                    st.snapshot_prev(
                        np.asarray(ob_cur["q_12"], dtype=np.float32),
                        st.obs36_hist[-1],
                        ob_cur["images"],
                    )

            # Build lockstep command array and next-tick render plan (t = 0, 7, 8, 15, 16, ...).
            active_mask = [False] * n
            cmds_12 = np.zeros((n, 12), dtype=np.float64)
            need_cam_mask = [False] * n
            flush_by_slot: dict[int, int] = {}
            next_tick = tick + 1

            for st in active_slots:
                cmd = st.action_queue.popleft()
                st.prev_cmd_12 = cmd.astype(np.float32).copy()
                cmds_12[st.slot_idx] = cmd
                active_mask[st.slot_idx] = True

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


def run_serial_vs_batched_parity_check(
    make_env_fn: Callable[[int], Any],
    client: Any,
    episode_specs: Sequence[Mapping[str, Any]],
    *,
    batched_num_envs: int = 4,
    n_obs_steps: int = 2,
    execution_horizon: int = 8,
    strict_900_steps: int = DEFAULT_STRICT_900_STEPS,
    strict_max_steps: int = DEFAULT_STRICT_MAX_STEPS,
    max_rw_steps: int | None = None,
    max_control_steps: int | None = None,
    render_every_tick: bool = False,
    taa_flush_renders: int = 2,
    flow_seed: int | None = None,
    flow_replicate: int = 0,
    noise_shape: Sequence[int] | None = None,
    hello_info: Mapping[str, Any] | None = None,
    vram_guard: Any = None,
    vram_check_interval_ticks: int = 8,
    parity_q_tol_rad: float | None = None,
) -> dict[str, Any]:
    """Compare matched ``N=1`` serial vs ``N=batched_num_envs`` on identical seeds."""
    shared_kwargs: dict[str, Any] = {
        "n_obs_steps": n_obs_steps,
        "execution_horizon": execution_horizon,
        "strict_900_steps": strict_900_steps,
        "strict_max_steps": strict_max_steps,
        "max_rw_steps": max_rw_steps,
        "max_control_steps": max_control_steps,
        "render_every_tick": render_every_tick,
        "taa_flush_renders": taa_flush_renders,
        "flow_seed": flow_seed,
        "flow_replicate": flow_replicate,
        "noise_shape": noise_shape,
        "hello_info": hello_info,
        "record_traces": True,
        "vram_guard": vram_guard,
        "vram_check_interval_ticks": vram_check_interval_ticks,
    }

    if vram_guard is not None:
        vram_guard.check_now("parity_serial_pre_env_init")
    env_1 = make_env_fn(1)
    try:
        if vram_guard is not None:
            vram_guard.check_now("parity_serial_post_env_init")
        res_1 = evaluate_seeds_batched(env_1, client, episode_specs, num_envs=1, **shared_kwargs)
    finally:
        if hasattr(env_1, "close"):
            env_1.close()
    serial_peak_vram = res_1.get("peak_total_vram_mib")

    if vram_guard is not None:
        vram_guard.check_now("parity_batched_pre_env_init")
    env_b = make_env_fn(batched_num_envs)
    try:
        if vram_guard is not None:
            vram_guard.check_now("parity_batched_post_env_init")
        res_b = evaluate_seeds_batched(env_b, client, episode_specs, num_envs=batched_num_envs, **shared_kwargs)
    finally:
        if hasattr(env_b, "close"):
            env_b.close()
    batched_peak_vram = res_b.get("peak_total_vram_mib")
    guard_report = vram_guard.report() if vram_guard is not None else None
    overall_peak_vram = guard_report.get("peak_total_vram_mib") if guard_report is not None else None

    by_seed_1 = {int(r["seed"]): r for r in res_1["results"]}
    by_seed_b = {int(r["seed"]): r for r in res_b["results"]}
    per_seed: list[dict[str, Any]] = []
    max_q_diff_all = 0.0
    all_verdicts_match = True
    all_q_within_tol = True
    compared_fields = (
        "strict_passed",
        "strict900_crosscheck_passed",
        "real_world_passed",
        "retreat_bonus",
        "strict_control_steps",
        "rw_control_steps",
        "strict_failure",
        "relaxed_failure",
        "guard_failure",
        "distractor_contact",
    )
    for seed in sorted(by_seed_1):
        r1, rb = by_seed_1[seed], by_seed_b[seed]
        t1, tb = r1["q_trace"], rb["q_trace"]
        min_t = min(t1.shape[0], tb.shape[0])
        q_diff = float(np.max(np.abs(t1[:min_t] - tb[:min_t]))) if min_t > 0 else 0.0
        max_q_diff_all = max(max_q_diff_all, q_diff)
        discrepancies: list[dict[str, Any]] = [
            {"field": k, "serial": r1.get(k), "batched": rb.get(k)}
            for k in compared_fields
            if r1.get(k) != rb.get(k)
        ]
        mismatches = [d["field"] for d in discrepancies]
        if t1.shape != tb.shape:
            mismatches.append("q_trace_shape")
            discrepancies.append({"field": "q_trace_shape", "serial": list(t1.shape), "batched": list(tb.shape)})
        if parity_q_tol_rad is not None and q_diff > float(parity_q_tol_rad):
            all_q_within_tol = False
            mismatches.append("max_q_diff_rad")
            discrepancies.append(
                {
                    "field": "max_q_diff_rad",
                    "serial": 0.0,
                    "batched": round(q_diff, 7),
                    "tol": float(parity_q_tol_rad),
                }
            )
        v_match = len(mismatches) == 0
        all_verdicts_match = all_verdicts_match and v_match
        per_seed.append(
            {
                "seed": seed,
                "split": r1.get("split"),
                "randomized": bool(r1.get("randomized", False)),
                "cube_pose_delta": dict(r1.get("cube_pose_delta") or {}),
                "verdict_match": v_match,
                "mismatched_fields": mismatches,
                "discrepancies": discrepancies,
                "strict_passed_serial": r1["strict_passed"],
                "strict_passed_batched": rb["strict_passed"],
                "strict900_serial": r1["strict900_crosscheck_passed"],
                "strict900_batched": rb["strict900_crosscheck_passed"],
                "rw_passed_serial": r1["real_world_passed"],
                "rw_passed_batched": rb["real_world_passed"],
                "retreat_bonus_serial": r1["retreat_bonus"],
                "retreat_bonus_batched": rb["retreat_bonus"],
                "strict_steps_serial": r1["strict_control_steps"],
                "strict_steps_batched": rb["strict_control_steps"],
                "rw_steps_serial": r1["rw_control_steps"],
                "rw_steps_batched": rb["rw_control_steps"],
                "steps_serial": r1["control_steps"],
                "steps_batched": rb["control_steps"],
                "strict_failure_serial": r1["strict_failure"],
                "strict_failure_batched": rb["strict_failure"],
                "relaxed_failure_serial": r1["relaxed_failure"],
                "relaxed_failure_batched": rb["relaxed_failure"],
                "guard_failure_serial": r1.get("guard_failure"),
                "guard_failure_batched": rb.get("guard_failure"),
                "wall_clock_s_serial": r1.get("wall_clock_s"),
                "wall_clock_s_batched": rb.get("wall_clock_s"),
                "max_q_diff_rad": round(q_diff, 7),
            }
        )
    speedup = (
        round(res_1["wall_clock_s"] / max(res_b["wall_clock_s"], 1e-6), 3) if res_b["wall_clock_s"] > 0 else None
    )
    parity_passed = bool(all_verdicts_match and all_q_within_tol)
    return {
        "eval_semantics_version": EVAL_SEMANTICS_VERSION,
        "batched_num_envs": batched_num_envs,
        "parity_passed": parity_passed,
        "all_verdicts_match": all_verdicts_match,
        "parity_q_tol_rad": float(parity_q_tol_rad) if parity_q_tol_rad is not None else None,
        "max_q_diff_rad": max_q_diff_all,
        "serial_wall_s": res_1["wall_clock_s"],
        "batched_wall_s": res_b["wall_clock_s"],
        "wall_speedup_x": speedup,
        "serial_peak_total_vram_mib": serial_peak_vram,
        "batched_peak_total_vram_mib": batched_peak_vram,
        "peak_total_vram_mib": overall_peak_vram,
        "vram_guard": guard_report,
        "per_seed": per_seed,
    }
