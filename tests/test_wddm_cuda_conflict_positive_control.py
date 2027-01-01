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
                "import os, sys, time, torch; "
                "x = torch.ones((1024, 1024), device='cuda', dtype=torch.float32); "
                "torch.cuda.synchronize(); "
                "print(f'CUDA_CHILD_PID={os.getpid()}', flush=True); "
                "print('READY', flush=True); "
                "time.sleep(15)"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    cuda_child_pid: int | None = None
    try:
        assert child.stdout is not None
        pid_line = child.stdout.readline().strip()
        assert pid_line.startswith("CUDA_CHILD_PID="), f"Missing child PID header: {pid_line!r}"
        cuda_child_pid = int(pid_line.split("=", 1)[1])
        line = child.stdout.readline().strip()
        assert line == "READY", f"Child CUDA allocator failed to start: {line!r}"

        # Verify cuda_child_pid equals or descends from launcher child.pid (uv trampoline safe).
        if cuda_child_pid != child.pid:
            ps = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={cuda_child_pid}').ParentProcessId",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            parent_text = (ps.stdout or "").strip()
            assert parent_text.isdigit() and int(parent_text) == child.pid, (
                f"Expected CUDA child {cuda_child_pid} to equal or descend from {child.pid}, got parent={parent_text!r}"
            )

        time.sleep(0.5)
        conflicts = gpu_guard.detect_conflicting_gpu_training_processes()
        pids = {int(c["pid"]) for c in conflicts if isinstance(c.get("pid"), int)}
        assert cuda_child_pid in pids, (
            f"FAIL-NEGATIVE: WDDM guard missed active CUDA child pid={cuda_child_pid} "
            f"(launcher={child.pid}); got {conflicts}"
        )
    finally:
        # Reap both the launcher and any separate uv-spawned CUDA child process.
        target_pids = [p for p in (cuda_child_pid, child.pid) if p is not None]
        for pid in dict.fromkeys(target_pids):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        try:
            child.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5.0)
