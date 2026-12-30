"""Dual-horizon evaluation semantics (ST900 / ST1050 frozen, RW1650 continued).

Pure-CPU helpers shared by ``eval_hybrid_policy_40seeds.py``,
``eval_hybrid_policy_40seeds_batched.py``, and ``batched_closed_loop.py``.

Key invariants:
- ``strict`` (ST900 crosscheck + ST1050) freezes at first strict failure,
  strict success, or ``strict_max_steps`` (1050) and NEVER terminates a lane
  on strict-only failure (such as in-jaw slip) or strict timeout.
- ``real_world`` (RW1650) continues up to ``max_rw_steps`` (1650) and passes
  ONLY when ``RealWorldTaskEvaluator.report()`` verifies ALL required flags
  (``reset_verified``, ``failure is None``, ``lift``, ``handover``,
  ``basket_settled``, ``final_contained_in_bin``, ``final_no_pad``) AND zero
  ``guard_failure`` / ``distractor_contact`` / ``camera_clip``.
- Genuine ``guard_failure`` and ``distractor_contact`` fail BOTH strict and
  RW immediately and stop the lane.
- ``derive_flow_seed`` matches installed ``serve_policy.py:121-127``
  (imported by ``eval_visual_policy.py:69``), which uses
  ``hashlib.blake2b(..., digest_size=8)`` (NOT SHA-256).
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from collections.abc import Mapping
from typing import Any

import numpy as np

EVAL_SEMANTICS_VERSION: str = "dual_st900_st1050_rw1650_v2"
DEFAULT_STRICT_900_STEPS: int = 900
DEFAULT_STRICT_MAX_STEPS: int = 1050
DEFAULT_MAX_RW_STEPS: int = 1650


def should_render_tick(
    tick: int,
    *,
    exec_h: int = 8,
    n_obs_steps: int = 2,
    render_every_tick: bool = False,
) -> tuple[bool, bool]:
    """Return ``(need_render, need_infer)`` for a 20 Hz control tick.

    With ``n_obs_steps >= 2`` and ``render_every_tick == False``, renders at
    ``t == 0``, ``t % exec_h == exec_h - 1`` (previous frame ``t - 1``), and
    ``t % exec_h == 0`` (current frame ``t``) — e.g. ``0, 7, 8, 15, 16, 23, 24, ...``
    for ``exec_h=8, n_obs_steps=2`` — yielding exact stride-1 ``[obs(t-1), obs(t)]``
    history at 4x fewer path-traced renders.
    """
    t = int(tick)
    h = int(exec_h)
    if t == 0:
        return True, True
    if h <= 1:
        return True, True
    need_infer = (t % h) == 0
    if render_every_tick:
        return True, need_infer
    need_prev = int(n_obs_steps) >= 2 and ((t % h) == (h - 1))
    return (need_infer or need_prev), need_infer


def resolve_tick_render_plan(
    tick: int,
    *,
    exec_h: int = 8,
    n_obs_steps: int = 2,
    render_every_tick: bool = False,
    last_rendered_tick: int | None = None,
    taa_flush_renders: int = 2,
) -> tuple[bool, bool, int]:
    """Return ``(need_render, need_infer, flush_renders)`` for a 20 Hz control tick.

    Emits ``flush_renders = max(0, taa_flush_renders)`` only when rendering resumes
    after ``>= 1`` skipped control ticks (e.g. tick 7 after skipping 1..6). Returns
    ``0`` at tick 0 and on consecutive rendered ticks (e.g. tick 8 after tick 7).
    """
    need_render, need_infer = should_render_tick(
        tick,
        exec_h=exec_h,
        n_obs_steps=n_obs_steps,
        render_every_tick=render_every_tick,
    )
    if not need_render:
        return False, need_infer, 0
    if int(tick) == 0:
        return True, need_infer, 0
    skipped = (
        (int(tick) - int(last_rendered_tick) - 1)
        if last_rendered_tick is not None
        else int(tick)
    )
    flush = max(0, int(taa_flush_renders)) if skipped > 0 else 0
    return True, need_infer, flush


def derive_flow_seed(
    flow_seed: int,
    case_id: str,
    replicate: int,
    control_tick: int,
) -> int:
    """Derive per-call 63-bit deterministic seed matching ``serve_policy.py``.

    Note: installed ``legacy-project/scripts/serve_policy.py:121-127``
    (imported by ``eval_visual_policy.py:69``) uses ``hashlib.blake2b(raw, digest_size=8)``
    rather than SHA-256; this matches the live server bit-for-bit.
    """
    raw = json.dumps(
        ["so101-flow-v1", int(flow_seed), str(case_id), int(replicate), int(control_tick)],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big") & ((1 << 63) - 1)


def synthesize_deterministic_noise(
    *,
    flow_seed: int,
    case_id: str,
    replicate: int,
    control_tick: int,
    noise_shape: list[int] | tuple[int, ...] = (1, 32, 12),
) -> np.ndarray:
    """Generate contiguous ``float32`` Gaussian noise using an isolated CPU ``torch.Generator``."""
    import torch

    shape = tuple(int(d) for d in noise_shape)
    if not shape or any(d <= 0 for d in shape):
        raise ValueError(f"noise_shape must contain positive integers, got {noise_shape!r}")
    derived_seed = derive_flow_seed(int(flow_seed), str(case_id), int(replicate), int(control_tick))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derived_seed)
    arr = torch.randn(shape, generator=gen, dtype=torch.float32).numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def fetch_raw_hello_metadata(client: Any, hello_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Enrich ``PolicyWireClient.hello()`` with raw header fields stripped by validation."""
    merged: dict[str, Any] = dict(hello_info or {})
    missing_keys = ("flow_seed", "flow_replicate", "n_obs_steps", "supports_noise", "supports_batch", "noise_shape")
    req_fn = getattr(client, "_request", None)
    if any(k not in merged for k in missing_keys) and callable(req_fn):
        with contextlib.suppress(Exception):
            raw_resp = req_fn({"cmd": "HELLO"})
            if isinstance(raw_resp, tuple) and len(raw_resp) == 2 and isinstance(raw_resp[0], Mapping):
                raw_header = raw_resp[0]
                for k in missing_keys:
                    if k in raw_header and k not in merged:
                        merged[k] = raw_header[k]
    return merged


def resolve_eval_noise_config(
    hello_info: Mapping[str, Any] | None,
    *,
    flow_seed: int | None,
    flow_replicate: int = 0,
    noise_shape_override: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Determine whether the client should synthesize deterministic per-lane DDIM noise."""
    info = dict(hello_info or {})
    raw_srv_seed = info.get("flow_seed")
    server_flow_seed = None if raw_srv_seed is None else int(raw_srv_seed)
    raw_srv_rep = info.get("flow_replicate")
    server_flow_replicate = 0 if raw_srv_rep is None else int(raw_srv_rep)
    supports_noise = bool(info.get("supports_noise", False))
    raw_ns = noise_shape_override if noise_shape_override is not None else info.get("noise_shape")

    def _validate_ns(ns: Any) -> list[int]:
        if not isinstance(ns, (list, tuple)) or len(ns) != 3 or any(int(d) <= 0 for d in ns):
            raise ValueError(f"Expected 3D positive noise_shape, got {ns!r}")
        return [int(d) for d in ns]

    if flow_seed is None:
        return {
            "flow_seed": server_flow_seed,
            "flow_replicate": server_flow_replicate if server_flow_seed is not None else int(flow_replicate),
            "synthesize_noise": False,
            "noise_shape": _validate_ns(raw_ns) if raw_ns is not None else None,
        }

    req_seed = int(flow_seed)
    req_rep = int(flow_replicate)
    if server_flow_seed is not None:
        if server_flow_seed != req_seed or server_flow_replicate != req_rep:
            raise ValueError(
                f"Flow seed mismatch between eval CLI ({req_seed}, replicate={req_rep}) "
                f"and policy server HELLO ({server_flow_seed}, replicate={server_flow_replicate})"
            )
        return {
            "flow_seed": req_seed,
            "flow_replicate": req_rep,
            "synthesize_noise": False,
            "noise_shape": _validate_ns(raw_ns) if raw_ns is not None else None,
        }

    if noise_shape_override is not None or (supports_noise and raw_ns is not None):
        return {
            "flow_seed": req_seed,
            "flow_replicate": req_rep,
            "synthesize_noise": True,
            "noise_shape": _validate_ns(raw_ns),
        }

    return {
        "flow_seed": req_seed,
        "flow_replicate": req_rep,
        "synthesize_noise": False,
        "noise_shape": None,
    }


def extract_stage_flags(ev: Any) -> dict[str, bool]:
    """Extract boolean stage flags from a strict or real-world evaluator without mutating it."""
    if ev is None:
        return {}
    out: dict[str, bool] = {}
    flags = getattr(ev, "flags", None)
    if isinstance(flags, Mapping):
        for k, v in flags.items():
            out[str(k)] = bool(v)
    report_fn = getattr(ev, "report", None)
    if callable(report_fn):
        with contextlib.suppress(Exception):
            rep = report_fn()
            if isinstance(rep, Mapping):
                stages = rep.get("stages")
                if isinstance(stages, Mapping):
                    for k, v in stages.items():
                        out[str(k)] = bool(v)
    return out


def map_strict_failure_reason(failure: str | None) -> str:
    """Map a strict evaluator failure key into a coarse category label."""
    if not failure:
        return "timeout"
    if failure == "wrist_camera_clearance_clip":
        return "camera_clip"
    if failure.startswith("forbidden_contact:") or failure == "distractor_contact":
        return "forbidden"
    if "slip" in failure or failure in (
        "object_fell_off_table",
        "dropped_object",
        "carried_object_environment_contact",
    ):
        return "drop"
    return "guard"


def _call_rw_update(rw_eval: Any, frame: Any, *, camera_clip: bool) -> None:
    update_fn = rw_eval.update
    sig = inspect.signature(update_fn)
    accepts_clip = any(
        name == "camera_clip" or p.kind == inspect.Parameter.VAR_KEYWORD
        for name, p in sig.parameters.items()
    )
    if accepts_clip:
        update_fn(frame, camera_clip=bool(camera_clip))
    else:
        update_fn(frame)
        if camera_clip and getattr(rw_eval, "failure", None) is None and callable(getattr(rw_eval, "_fail", None)):
            rw_eval._fail("wrist_camera_clearance_clip")


class DualEvalTracker:
    """Track frozen strict (ST900/ST1050) and continued real-world (RW1650) evaluators.

    Substep update contract (avoids double-calling ``.update()``):
    - Pass ``frame=<Frame>`` when the caller has NOT yet called ``strict_eval.update(frame)``
      or ``rw_eval.update(frame, ...)`` on this substep. ``DualEvalTracker`` calls
      ``rw_eval.update(frame, camera_clip=camera_clip)`` and calls ``strict_eval.update(frame)``
      only while ``not strict_done and control_tick < strict_max_steps and not camera_clip``.
    - Pass ``frame=None`` when the caller ALREADY invoked the evaluators for this substep;
      ``DualEvalTracker`` performs pure state tracking/freezing only (and marks
      ``rw_eval._fail(...)`` on ``guard_failure``, ``distractor_contact``, or ``camera_clip``
      if not already failed).
    """

    def __init__(
        self,
        strict_900_steps: int = DEFAULT_STRICT_900_STEPS,
        strict_max_steps: int = DEFAULT_STRICT_MAX_STEPS,
        max_rw_steps: int = DEFAULT_MAX_RW_STEPS,
    ) -> None:
        self.strict_900_steps = int(strict_900_steps)
        self.strict_max_steps = int(strict_max_steps)
        self.max_rw_steps = int(max_rw_steps)

        self.strict_done: bool = False
        self.strict_passed: bool = False
        self.strict900_passed: bool = False
        self.strict_steps: int | None = None
        self.strict_failure: str | None = None
        self.strict_reason: str | None = None
        self.strict_stages: dict[str, bool] = {}

        self.rw_steps: int = 0
        self.guard_failure: str | None = None
        self.guard_detail: Any = None
        self.distractor_contact: str | None = None
        self.camera_clip: bool = False
        self.lane_done: bool = False

    def _freeze_strict(
        self,
        strict_eval: Any,
        *,
        passed: bool,
        failure: str | None,
        reason: str,
        steps: int,
    ) -> None:
        if self.strict_done:
            return
        self.strict_done = True
        self.strict_steps = int(steps)
        self.strict_failure = str(failure) if failure is not None else None
        self.strict_reason = str(reason)
        self.strict_passed = bool(passed and self.strict_failure is None)
        self.strict900_passed = bool(self.strict_passed and self.strict_steps <= self.strict_900_steps)
        self.strict_stages = extract_stage_flags(strict_eval)

    def _fail_rw(self, rw_eval: Any, reason: str) -> None:
        if rw_eval is not None and callable(getattr(rw_eval, "_fail", None)):
            rw_eval._fail(str(reason))

    def record_substep(
        self,
        strict_eval: Any,
        rw_eval: Any,
        *,
        control_tick: int,
        frame: Any = None,
        camera_clip: bool = False,
        distractor_contact: str | None = None,
        guard_failure: str | None = None,
        guard_detail: Any = None,
    ) -> None:
        """Record one 60 Hz physics substep and freeze strict state when triggered."""
        if self.lane_done:
            return
        tick = int(control_tick)
        step_num = tick + 1
        self.rw_steps = max(self.rw_steps, step_num)

        if guard_failure is not None:
            g_key = str(guard_failure)
            self.guard_failure = g_key
            self.guard_detail = guard_detail
            self._fail_rw(rw_eval, g_key)
            self._freeze_strict(
                strict_eval,
                passed=False,
                failure=g_key,
                reason="guard",
                steps=step_num,
            )
            self.lane_done = True
            return

        if distractor_contact is not None:
            self.distractor_contact = str(distractor_contact)
            self._fail_rw(rw_eval, "distractor_contact")
            self._freeze_strict(
                strict_eval,
                passed=False,
                failure="distractor_contact",
                reason="forbidden",
                steps=step_num,
            )
            self.lane_done = True
            return

        if camera_clip:
            self.camera_clip = True

        if frame is not None and rw_eval is not None:
            _call_rw_update(rw_eval, frame, camera_clip=bool(camera_clip))
        elif camera_clip and rw_eval is not None and getattr(rw_eval, "failure", None) is None:
            self._fail_rw(rw_eval, "wrist_camera_clearance_clip")

        if not self.strict_done and tick < self.strict_max_steps:
            if camera_clip:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure="wrist_camera_clearance_clip",
                    reason="camera_clip",
                    steps=step_num,
                )
            else:
                if frame is not None and strict_eval is not None:
                    strict_eval.update(frame)
                if strict_eval is not None:
                    st_fail = getattr(strict_eval, "failure", None)
                    st_succ = bool(getattr(strict_eval, "success", False))
                    if st_fail is not None:
                        self._freeze_strict(
                            strict_eval,
                            passed=False,
                            failure=str(st_fail),
                            reason=map_strict_failure_reason(str(st_fail)),
                            steps=step_num,
                        )
                    elif st_succ:
                        self._freeze_strict(
                            strict_eval,
                            passed=True,
                            failure=None,
                            reason="success",
                            steps=step_num,
                        )

    def record_tick_complete(
        self,
        strict_eval: Any,
        rw_eval: Any,
        *,
        steps_done: int,
    ) -> bool:
        """Finalize strict timeout if reached and return whether the lane is done."""
        done_steps = int(steps_done)
        self.rw_steps = max(self.rw_steps, done_steps)

        if not self.strict_done and done_steps >= self.strict_max_steps:
            st_fail = None if strict_eval is None else getattr(strict_eval, "failure", None)
            st_succ = bool(strict_eval is not None and getattr(strict_eval, "success", False))
            if st_fail is not None:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure=str(st_fail),
                    reason=map_strict_failure_reason(str(st_fail)),
                    steps=self.strict_max_steps,
                )
            elif st_succ:
                self._freeze_strict(
                    strict_eval,
                    passed=True,
                    failure=None,
                    reason="success",
                    steps=self.strict_max_steps,
                )
            else:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure=None,
                    reason="timeout",
                    steps=self.strict_max_steps,
                )

        rw_failure = None if rw_eval is None else getattr(rw_eval, "failure", None)
        rw_flags = getattr(rw_eval, "flags", None) if rw_eval is not None else None
        rw_retreat = bool(isinstance(rw_flags, Mapping) and rw_flags.get("retreat_bonus", False))
        if (
            self.guard_failure is not None
            or self.distractor_contact is not None
            or rw_failure is not None
            or rw_retreat
            or done_steps >= self.max_rw_steps
        ):
            self.lane_done = True
        return self.lane_done

    def finalize(self, strict_eval: Any, rw_eval: Any) -> dict[str, Any]:
        """Emit authoritative dual-horizon verdict strictly from ``report()``."""
        if not self.strict_done:
            st_fail = None if strict_eval is None else getattr(strict_eval, "failure", None)
            st_succ = bool(strict_eval is not None and getattr(strict_eval, "success", False))
            if self.guard_failure is not None:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure=self.guard_failure,
                    reason="guard",
                    steps=self.rw_steps,
                )
            elif self.distractor_contact is not None:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure="distractor_contact",
                    reason="forbidden",
                    steps=self.rw_steps,
                )
            elif self.camera_clip:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure="wrist_camera_clearance_clip",
                    reason="camera_clip",
                    steps=self.rw_steps,
                )
            elif st_fail is not None:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure=str(st_fail),
                    reason=map_strict_failure_reason(str(st_fail)),
                    steps=self.rw_steps,
                )
            elif st_succ:
                self._freeze_strict(
                    strict_eval,
                    passed=True,
                    failure=None,
                    reason="success",
                    steps=self.rw_steps,
                )
            else:
                self._freeze_strict(
                    strict_eval,
                    passed=False,
                    failure=None,
                    reason="timeout",
                    steps=self.rw_steps,
                )

        rw_rep: dict[str, Any] | None = None
        report_fn = getattr(rw_eval, "report", None) if rw_eval is not None else None
        if callable(report_fn):
            cand = report_fn()
            if isinstance(cand, Mapping):
                rw_rep = dict(cand)

        rw_flags = extract_stage_flags(rw_eval)
        if rw_rep is not None and isinstance(rw_rep.get("stages"), Mapping):
            for k, v in rw_rep["stages"].items():
                rw_flags[str(k)] = bool(v)

        rw_failure_attr = None if rw_eval is None else getattr(rw_eval, "failure", None)
        rw_rep_failure = rw_rep.get("failure") if rw_rep is not None else None
        relaxed_failure = (
            self.guard_failure
            or ("distractor_contact" if self.distractor_contact is not None else None)
            or (str(rw_rep_failure) if rw_rep_failure is not None else None)
            or (str(rw_failure_attr) if rw_failure_attr is not None else None)
            or ("wrist_camera_clearance_clip" if self.camera_clip else None)
        )

        # NEVER treat basket_settled alone as RW pass: require full RealWorldTaskEvaluator.report() contract.
        if rw_rep is None or "real_world_passed" not in rw_rep:
            real_world_passed = False
        else:
            real_world_passed = bool(
                rw_rep.get("real_world_passed", False)
                and self.guard_failure is None
                and self.distractor_contact is None
                and not self.camera_clip
                and relaxed_failure is None
                and bool(rw_rep.get("reset_verified", False))
                and bool(rw_flags.get("lift", False))
                and bool(rw_flags.get("handover", False))
                and bool(rw_flags.get("basket_settled", False))
                and bool(rw_rep.get("final_contained_in_bin", False))
                and bool(rw_rep.get("final_no_pad", False))
            )

        retreat_bonus = bool(real_world_passed and rw_flags.get("retreat_bonus", False))

        if self.guard_failure is not None:
            rw_reason = "guard"
        elif self.distractor_contact is not None:
            rw_reason = "forbidden"
        elif self.camera_clip:
            rw_reason = "camera_clip"
        elif retreat_bonus:
            rw_reason = "success_with_retreat"
        elif real_world_passed:
            rw_reason = "success_placed"
        elif rw_rep is not None and rw_rep.get("rw_reason") is not None:
            rw_reason = str(rw_rep["rw_reason"])
        elif relaxed_failure is not None:
            rw_reason = "forbidden" if relaxed_failure.startswith("forbidden_contact:") else "guard"
        else:
            rw_reason = "timeout"

        slip_flag = (
            (bool(rw_rep.get("minor_slip_retained_and_placed", False)) if rw_rep is not None else False)
            or (bool(rw_rep.get("strict_slip_exceeded", False)) if rw_rep is not None else False)
            or (bool(getattr(rw_eval, "strict_slip_exceeded", False)) if rw_eval is not None else False)
        )
        minor_slip_retained_and_placed = bool(real_world_passed and slip_flag)

        strict_steps = int(self.strict_steps if self.strict_steps is not None else self.rw_steps)
        return {
            "eval_semantics_version": EVAL_SEMANTICS_VERSION,
            "strict_passed": bool(self.strict_passed),
            "strict900_crosscheck_passed": bool(self.strict900_passed),
            "real_world_passed": real_world_passed,
            "relaxed_passed": real_world_passed,
            "retreat_bonus": retreat_bonus,
            "strict_control_steps": strict_steps,
            "rw_control_steps": int(self.rw_steps),
            "control_steps": int(self.rw_steps),
            "strict_failure": self.strict_failure,
            "relaxed_failure": relaxed_failure,
            "guard_failure": self.guard_failure,
            "distractor_contact": self.distractor_contact,
            "strict_stages": dict(self.strict_stages),
            "rw_stages": rw_flags,
            "rw_reason": rw_reason,
            "minor_slip_retained_and_placed": minor_slip_retained_and_placed,
        }


__all__ = [
    "DEFAULT_MAX_RW_STEPS",
    "DEFAULT_STRICT_900_STEPS",
    "DEFAULT_STRICT_MAX_STEPS",
    "EVAL_SEMANTICS_VERSION",
    "DualEvalTracker",
    "derive_flow_seed",
    "extract_stage_flags",
    "fetch_raw_hello_metadata",
    "map_strict_failure_reason",
    "resolve_eval_noise_config",
    "resolve_tick_render_plan",
    "should_render_tick",
    "synthesize_deterministic_noise",
]
