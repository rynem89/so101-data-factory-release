"""Standalone Windows WDDM CUDA conflict positive-control test (marked sim_deps).

Spawns a real bounded child CUDA allocation (4 MiB) when run on a CUDA-capable host and
asserts ``detect_conflicting_gpu_training_processes`` detects and blocks it fail-closed.
Skips cleanly when executed on CPU-only hosts (``CUDA_VISIBLE_DEVICES=""``) or Linux.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from bimanual_so101.sim import gpu_guard


@pytest.mark.sim_deps
def test_wddm_cuda_conflict_positive_control() -> None:
    if os.name != "nt":
        pytest.skip("Windows WDDM positive control only.")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        pytest.skip("CPU-only mode (CUDA_VISIBLE_DEVICES='').")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable.")

    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys, time, torch; "
                "x = torch.ones((1024, 1024), device='cuda', dtype=torch.float32); "
                "torch.cuda.synchronize(); "
                "print('READY', flush=True); "
                "time.sleep(15)"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        line = child.stdout.readline().strip()
        assert line == "READY", f"Child CUDA allocator failed to start: {line!r}"
        time.sleep(0.5)
        conflicts = gpu_guard.detect_conflicting_gpu_training_processes()
        pids = {int(c["pid"]) for c in conflicts if isinstance(c.get("pid"), int)}
        assert child.pid in pids, (
            f"FAIL-NEGATIVE: WDDM guard missed active CUDA child pid={child.pid}; got {conflicts}"
        )
    finally:
        child.terminate()
        try:
            child.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5.0)
