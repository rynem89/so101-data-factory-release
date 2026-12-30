"""Fail-closed total GPU VRAM guard, port check, and canonical eval seed classification.

Used identically by both serial (``eval_hybrid_policy_40seeds.py``) and batched
(``eval_hybrid_policy_40seeds_batched.py``) evaluators. Never kills external processes:
breaches raise ``VramGuardError`` so enclosing context managers cleanly tear down ONLY
the owned simulator and ``managed_policy_server`` subprocess.
"""

from __future__ import annotations

import math
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

DEFAULT_MAX_TOTAL_VRAM_MIB: float = 28_672.0
NOMINAL_SEED_RANGE: tuple[int, int] = (5000, 5019)
RANDOM_SEED_RANGE: tuple[int, int] = (5100, 5119)


class VramGuardError(RuntimeError):
    """Raised fail-closed when total GPU VRAM exceeds cap or telemetry read fails."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        max_total_vram_mib: float,
        peak_total_vram_mib: float | None = None,
        last_vram_mib: float | None = None,
        sample_count: int = 0,
        stage: str = "",
        milestones: dict[str, float] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.max_total_vram_mib = float(max_total_vram_mib)
        self.peak_total_vram_mib = peak_total_vram_mib
        self.last_vram_mib = last_vram_mib
        self.sample_count = int(sample_count)
        self.stage = str(stage)
        self.milestones = dict(milestones or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": str(self),
            "reason": self.reason,
            "stage": self.stage,
            "max_total_vram_mib": round(self.max_total_vram_mib, 1),
            "peak_total_vram_mib": (
                round(self.peak_total_vram_mib, 1) if self.peak_total_vram_mib is not None else None
            ),
            "last_vram_mib": round(self.last_vram_mib, 1) if self.last_vram_mib is not None else None,
            "sample_count": self.sample_count,
            "milestones": {k: round(float(v), 1) for k, v in self.milestones.items()},
        }


def query_total_gpu_vram_mib_strict(
    nvidia_smi_bin: str = "nvidia-smi",
    timeout_s: float = 5.0,
) -> float:
    """Read total GPU VRAM used (MiB, all processes incl. desktop) fail-closed."""
    try:
        proc = subprocess.run(
            [str(nvidia_smi_bin), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
    except Exception as exc:
        raise VramGuardError(
            f"telemetry_read_failed: {nvidia_smi_bin} invocation failed: {exc}",
            reason="telemetry_read_failed",
            max_total_vram_mib=DEFAULT_MAX_TOTAL_VRAM_MIB,
        ) from exc
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-240:]
        raise VramGuardError(
            f"telemetry_read_failed: {nvidia_smi_bin} exited {proc.returncode}: {err_tail}",
            reason="telemetry_read_failed",
            max_total_vram_mib=DEFAULT_MAX_TOTAL_VRAM_MIB,
        )
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise VramGuardError(
            f"telemetry_read_failed: {nvidia_smi_bin} returned empty output",
            reason="telemetry_read_failed",
            max_total_vram_mib=DEFAULT_MAX_TOTAL_VRAM_MIB,
        )
    raw = lines[0].strip()
    try:
        used_mib = float(raw)
    except ValueError as exc:
        raise VramGuardError(
            f"telemetry_read_failed: non-numeric memory.used={raw!r}",
            reason="telemetry_read_failed",
            max_total_vram_mib=DEFAULT_MAX_TOTAL_VRAM_MIB,
        ) from exc
    if not math.isfinite(used_mib) or used_mib < 0.0:
        raise VramGuardError(
            f"telemetry_read_failed: invalid memory.used={used_mib!r}",
            reason="telemetry_read_failed",
            max_total_vram_mib=DEFAULT_MAX_TOTAL_VRAM_MIB,
        )
    return used_mib


class TotalVramGuard:
    """Continuously samples total GPU VRAM (background thread + synchronous checkpoints)."""

    def __init__(
        self,
        *,
        max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
        poll_interval_s: float = 1.0,
        query_fn: Callable[[], float] | None = None,
        enabled: bool = True,
    ) -> None:
        if float(max_total_vram_mib) <= 0.0:
            raise ValueError(f"max_total_vram_mib must be > 0, got {max_total_vram_mib}")
        if float(poll_interval_s) <= 0.0:
            raise ValueError(f"poll_interval_s must be > 0, got {poll_interval_s}")
        self.max_total_vram_mib = float(max_total_vram_mib)
        self.poll_interval_s = float(poll_interval_s)
        self._query_fn: Callable[[], float] = query_fn if query_fn is not None else query_total_gpu_vram_mib_strict
        self.enabled = bool(enabled)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.startup_vram_mib: float | None = None
        self.last_vram_mib: float | None = None
        self.peak_total_vram_mib: float = 0.0
        self.sample_count: int = 0
        self.milestones: dict[str, float] = {}
        self.breach_error: VramGuardError | None = None

    def _record_sample(self, stage: str) -> float:
        try:
            used = float(self._query_fn())
            if not math.isfinite(used) or used < 0.0:
                raise ValueError(f"invalid non-finite/negative VRAM reading: {used!r}")
        except VramGuardError as exc:
            with self._lock:
                if self.breach_error is None:
                    self.breach_error = VramGuardError(
                        str(exc),
                        reason=exc.reason,
                        max_total_vram_mib=self.max_total_vram_mib,
                        peak_total_vram_mib=self.peak_total_vram_mib if self.sample_count > 0 else None,
                        last_vram_mib=self.last_vram_mib,
                        sample_count=self.sample_count,
                        stage=stage,
                        milestones=self.milestones,
                    )
                err = self.breach_error
            raise err from exc
        except Exception as exc:
            with self._lock:
                if self.breach_error is None:
                    self.breach_error = VramGuardError(
                        f"telemetry_read_failed at {stage}: {exc}",
                        reason="telemetry_read_failed",
                        max_total_vram_mib=self.max_total_vram_mib,
                        peak_total_vram_mib=self.peak_total_vram_mib if self.sample_count > 0 else None,
                        last_vram_mib=self.last_vram_mib,
                        sample_count=self.sample_count,
                        stage=stage,
                        milestones=self.milestones,
                    )
                err = self.breach_error
            raise err from exc

        with self._lock:
            self.sample_count += 1
            if self.startup_vram_mib is None:
                self.startup_vram_mib = used
            self.last_vram_mib = used
            if used > self.peak_total_vram_mib:
                self.peak_total_vram_mib = used
            prev_m = self.milestones.get(stage)
            if prev_m is None or used > prev_m:
                self.milestones[stage] = used
            if used > self.max_total_vram_mib and self.breach_error is None:
                self.breach_error = VramGuardError(
                    f"vram_cap_exceeded at {stage}: {used:.1f} MiB > {self.max_total_vram_mib:.1f} MiB",
                    reason="vram_cap_exceeded",
                    max_total_vram_mib=self.max_total_vram_mib,
                    peak_total_vram_mib=self.peak_total_vram_mib,
                    last_vram_mib=used,
                    sample_count=self.sample_count,
                    stage=stage,
                    milestones=self.milestones,
                )
            err = self.breach_error
        if err is not None:
            raise err
        return used

    def check_now(self, stage: str = "check") -> float:
        """Synchronously sample VRAM and raise ``VramGuardError`` if breached or failed."""
        if not self.enabled:
            return 0.0
        with self._lock:
            existing = self.breach_error
        if existing is not None:
            raise existing
        return self._record_sample(stage)

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            try:
                self._record_sample("background_poll")
            except VramGuardError:
                return

    def __enter__(self) -> TotalVramGuard:
        if self.enabled:
            self.check_now("startup_preflight")
            self._stop.clear()
            self._thread = threading.Thread(target=self._poll_loop, name="so101-vram-guard", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.poll_interval_s * 2.0))
            self._thread = None
        if exc_type is None and self.enabled and self.breach_error is not None:
            raise self.breach_error

    def report(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "max_total_vram_mib": round(self.max_total_vram_mib, 1),
                "startup_vram_mib": round(self.startup_vram_mib, 1) if self.startup_vram_mib is not None else None,
                "peak_total_vram_mib": round(self.peak_total_vram_mib, 1) if self.sample_count > 0 else None,
                "last_vram_mib": round(self.last_vram_mib, 1) if self.last_vram_mib is not None else None,
                "sample_count": self.sample_count,
                "poll_interval_s": self.poll_interval_s,
                "milestones": {k: round(float(v), 1) for k, v in self.milestones.items()},
                "breached": self.breach_error is not None,
                "breach_reason": self.breach_error.reason if self.breach_error is not None else None,
                "breach_stage": self.breach_error.stage if self.breach_error is not None else None,
            }


def assert_tcp_port_free(host: str, port: int, timeout_s: float = 0.5) -> None:
    """Fail closed if an existing process is already listening on ``host:port``."""
    try:
        with socket.create_connection((str(host), int(port)), timeout=float(timeout_s)):
            pass
    except OSError:
        return
    raise RuntimeError(
        f"Endpoint {host}:{int(port)} is already accepting TCP connections; "
        "refusing autostart to avoid colliding with or attaching to an unowned policy server."
    )


DEV8_NOMINAL_RANGE: tuple[int, int] = (961100, 961103)
DEV8_RANDOM_RANGE: tuple[int, int] = (961000, 961003)
DEV4_NOMINAL_RANGE: tuple[int, int] = (962100, 962101)
DEV4_RANDOM_RANGE: tuple[int, int] = (962000, 962001)


def classify_eval_seed(seed: int, *, allow_dev_splits: bool = False) -> tuple[str, bool]:
    """Classify canonical 40-seed eval IDs into ``(split_name, randomized)`` fail-closed.

    - ``5000..5019`` -> ``("val_nominal_20", False)``
    - ``5100..5119`` -> ``("val_random_20", True)``
    """
    s = int(seed)
    if NOMINAL_SEED_RANGE[0] <= s <= NOMINAL_SEED_RANGE[1]:
        return "val_nominal_20", False
    if RANDOM_SEED_RANGE[0] <= s <= RANDOM_SEED_RANGE[1]:
        return "val_random_20", True
    if allow_dev_splits:
        if DEV8_NOMINAL_RANGE[0] <= s <= DEV8_NOMINAL_RANGE[1]:
            return "dev8_nominal_4", False
        if DEV8_RANDOM_RANGE[0] <= s <= DEV8_RANDOM_RANGE[1]:
            return "dev8_random_4", True
        if DEV4_NOMINAL_RANGE[0] <= s <= DEV4_NOMINAL_RANGE[1]:
            return "dev4_nominal_2", False
        if DEV4_RANDOM_RANGE[0] <= s <= DEV4_RANDOM_RANGE[1]:
            return "dev4_random_2", True
    raise ValueError(
        f"Seed {s} is outside canonical eval ranges "
        f"nominal={NOMINAL_SEED_RANGE[0]}..{NOMINAL_SEED_RANGE[1]} and "
        f"random={RANDOM_SEED_RANGE[0]}..{RANDOM_SEED_RANGE[1]}"
    )


def sleep_poll_hint(guard: TotalVramGuard | None, stage: str) -> None:
    """Optional check helper for long loops."""
    if guard is not None:
        guard.check_now(stage)
    time.sleep(0.0)


__all__ = [
    "DEFAULT_MAX_TOTAL_VRAM_MIB",
    "NOMINAL_SEED_RANGE",
    "RANDOM_SEED_RANGE",
    "TotalVramGuard",
    "VramGuardError",
    "assert_tcp_port_free",
    "classify_eval_seed",
    "query_total_gpu_vram_mib_strict",
]
