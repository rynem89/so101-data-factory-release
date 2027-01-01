"""Pure-CPU unit & subprocess tests for canonical owner PID verification (POSIX + Windows venv shim)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bimanual_so101.core.ownership import check_canonical_owner_pid, verify_canonical_owner_pid

REPO_ROOT = Path(__file__).resolve().parents[1]


def _win_base_kwargs(**overrides):
    base = {
        "os_name": "nt",
        "env": {"SO101_OWNER_PID": "100"},
        "current_pid": 300,
        "parent_pid": 200,
        "ppid_map_fn": lambda: {100: 50, 200: 100, 300: 200},
        "process_times_fn": lambda pid: {100: 1000, 200: 1050, 300: 1100}.get(pid),
        "process_image_fn": lambda pid: {
            100: r"C:\repo\.venv-cpu\Scripts\python.exe",
            200: r"C:\repo\.venv-sim\Scripts\venvlauncher.exe",
            300: r"C:\Users\dev\AppData\Local\Python\python312\python.exe",
        }.get(pid),
        "sys_prefix": r"C:\repo\.venv-sim",
        "sys_base_prefix": r"C:\Users\dev\AppData\Local\Python\python312",
        "sys_executable": r"C:\repo\.venv-sim\Scripts\python.exe",
        "in_job_fn": lambda: True,
    }
    base.update(overrides)
    return base


def test_real_subprocess_direct_owner_passes() -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT / "src"), SO101_OWNER_PID=str(os.getpid()))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from bimanual_so101.core.ownership import verify_canonical_owner_pid; "
            "print(json.dumps(verify_canonical_owner_pid('SO101_OWNER_PID')))",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    diag = json.loads(proc.stdout)
    assert diag["reason"] == "ok"
    assert diag["mode"] in ("direct_parent", "windows_venv_shim_single_hop")
    assert diag["owner_pid"] == os.getpid()


def test_windows_venv_shim_positive_control() -> None:
    ok, diag = check_canonical_owner_pid(**_win_base_kwargs())
    assert ok is True, diag
    assert diag["mode"] == "windows_venv_shim_single_hop"
    assert diag["launcher_pid"] == 200
    assert diag["worker_in_job"] is True

    # Also accept Scripts\python.exe as the single-hop venv shim
    ok2, diag2 = check_canonical_owner_pid(
        **_win_base_kwargs(
            process_image_fn=lambda pid: {
                200: r"C:\repo\.venv-sim\Scripts\python.exe",
                300: r"C:\Users\dev\AppData\Local\Python\python312\python.exe",
            }.get(pid)
        )
    )
    assert ok2 is True and diag2["mode"] == "windows_venv_shim_single_hop"


def test_windows_direct_parent_passes_without_snapshot() -> None:
    ok, diag = check_canonical_owner_pid(
        os_name="nt",
        env={"SO101_OWNER_PID": "200"},
        current_pid=300,
        parent_pid=200,
        ppid_map_fn=lambda: (_ for _ in ()).throw(AssertionError("must not snapshot on direct match")),
    )
    assert ok is True and diag["mode"] == "direct_parent"


def test_posix_rejects_grandparent_even_with_shim_enabled() -> None:
    ok, diag = check_canonical_owner_pid(**_win_base_kwargs(os_name="posix"))
    assert ok is False and diag["reason"] == "posix_parent_pid_mismatch"


@pytest.mark.parametrize(
    "label,overrides,expected_reason",
    [
        ("missing_env", {"env": {}}, "missing_or_invalid_owner_pid_env"),
        ("unrelated_pid", {"env": {"SO101_OWNER_PID": "9999"}}, "ancestry_depth_exceeded_or_owner_mismatch"),
        (
            "depth_3_chain",
            {
                "ppid_map_fn": lambda: {100: 50, 150: 100, 200: 150, 300: 200},
                "process_times_fn": lambda pid: {100: 1000, 150: 1020, 200: 1050, 300: 1100}.get(pid),
            },
            "ancestry_depth_exceeded_or_owner_mismatch",
        ),
        (
            "non_python_cmd_shim",
            {
                "process_image_fn": lambda pid: {
                    200: r"C:\Windows\System32\cmd.exe",
                    300: r"C:\Users\dev\AppData\Local\Python\python312\python.exe",
                }.get(pid)
            },
            "launcher_not_python_or_venv_shim",
        ),
        (
            "non_python_powershell_shim",
            {
                "process_image_fn": lambda pid: {
                    200: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
                    300: r"C:\Users\dev\AppData\Local\Python\python312\python.exe",
                }.get(pid)
            },
            "launcher_not_python_or_venv_shim",
        ),
        (
            "launcher_outside_active_venv",
            {
                "process_image_fn": lambda pid: {
                    200: r"C:\Temp\evil\python.exe",
                    300: r"C:\Users\dev\AppData\Local\Python\python312\python.exe",
                }.get(pid)
            },
            "launcher_outside_active_venv_prefix",
        ),
        (
            "ctime_inversion_owner_newer_than_launcher",
            {"process_times_fn": lambda pid: {100: 2000, 200: 1050, 300: 1100}.get(pid)},
            "process_creation_time_inversion_possible_pid_reuse",
        ),
        (
            "ctime_inversion_launcher_newer_than_worker",
            {"process_times_fn": lambda pid: {100: 1000, 200: 1200, 300: 1100}.get(pid)},
            "process_creation_time_inversion_possible_pid_reuse",
        ),
        (
            "missing_creation_time",
            {"process_times_fn": lambda pid: {100: 1000, 200: None, 300: 1100}.get(pid)},
            "process_creation_time_unavailable",
        ),
        (
            "missing_launcher_image",
            {"process_image_fn": lambda pid: {300: r"C:\Users\dev\AppData\Local\Python\python312\python.exe"}.get(pid)},
            "process_image_path_unavailable",
        ),
        (
            "worker_not_in_job",
            {"in_job_fn": lambda: False},
            "worker_not_in_expected_job_object",
        ),
    ],
)
def test_windows_venv_shim_negative_controls_fail_closed(label, overrides, expected_reason) -> None:
    ok, diag = check_canonical_owner_pid(**_win_base_kwargs(**overrides))
    assert ok is False, f"{label} unexpectedly passed: {diag}"
    assert diag["reason"] == expected_reason, f"{label}: {diag}"
    with pytest.raises(PermissionError, match=expected_reason):
        verify_canonical_owner_pid(**_win_base_kwargs(**overrides))
