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


def test_windows_uv_junction_cpython_312_to_312_16_passes_and_rejects_impostor() -> None:
    junction_prefix = r"C:\Users\dev\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none"
    real_prefix = r"C:\Users\dev\AppData\Roaming\uv\python\cpython-3.12.16-windows-x86_64-none"

    def _resolve_uv_junction(p: str) -> str:
        low = p.lower()
        jp_low = junction_prefix.lower()
        if low == jp_low or low.startswith(jp_low + "\\"):
            return real_prefix + p[len(junction_prefix) :]
        return p

    ok, diag = check_canonical_owner_pid(
        **_win_base_kwargs(
            process_image_fn=lambda pid: {
                100: r"C:\repo\.venv-cpu\Scripts\python.exe",
                200: r"C:\repo\.venv-sim\Scripts\venvlauncher.exe",
                300: rf"\\?\{real_prefix}\python.exe",
            }.get(pid),
            sys_base_prefix=junction_prefix,
            sys_base_executable=rf"{junction_prefix}\python.exe",
            resolve_path_fn=_resolve_uv_junction,
            samefile_fn=lambda a, b: _resolve_uv_junction(a).lower() == _resolve_uv_junction(b).lower(),
        )
    )
    assert ok is True, diag
    assert diag["mode"] == "windows_venv_shim_single_hop"
    assert diag["worker_image_resolved"].lower() == rf"{real_prefix}\python.exe".lower()

    # Negative: impostor python.exe outside resolved junction target MUST fail closed.
    ok_bad, diag_bad = check_canonical_owner_pid(
        **_win_base_kwargs(
            process_image_fn=lambda pid: {
                100: r"C:\repo\.venv-cpu\Scripts\python.exe",
                200: r"C:\repo\.venv-sim\Scripts\venvlauncher.exe",
                300: r"C:\Temp\evil\python.exe",
            }.get(pid),
            sys_base_prefix=junction_prefix,
            sys_base_executable=rf"{junction_prefix}\python.exe",
            resolve_path_fn=_resolve_uv_junction,
            samefile_fn=lambda a, b: _resolve_uv_junction(a).lower() == _resolve_uv_junction(b).lower(),
        )
    )
    assert ok_bad is False, diag_bad
    assert diag_bad["reason"] == "worker_image_not_python_in_venv_or_base_prefix"


def test_real_filesystem_junction_or_symlink_identity(tmp_path: Path) -> None:
    """Exercise real Path.resolve(strict=True) + os.path.samefile across a directory junction/symlink."""
    real_base = tmp_path / "cpython-3.12.16-windows-x86_64-none"
    alias_base = tmp_path / "cpython-3.12-windows-x86_64-none"
    venv_dir = tmp_path / ".venv-sim"
    scripts_dir = venv_dir / "Scripts"
    impostor_dir = tmp_path / "impostor"
    real_base.mkdir()
    scripts_dir.mkdir(parents=True)
    impostor_dir.mkdir()

    real_py = real_base / "python.exe"
    launcher_py = scripts_dir / "venvlauncher.exe"
    impostor_py = impostor_dir / "python.exe"
    real_py.write_bytes(b"real-python")
    launcher_py.write_bytes(b"venv-launcher")
    impostor_py.write_bytes(b"impostor-python")

    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(alias_base), str(real_base)], check=True, capture_output=True)
    else:
        os.symlink(real_base, alias_base, target_is_directory=True)

    # Note: deliberately NO mocked resolve_path_fn or samefile_fn!
    ok, diag = check_canonical_owner_pid(
        os_name="nt",
        env={"SO101_OWNER_PID": "100"},
        current_pid=300,
        parent_pid=200,
        ppid_map_fn=lambda: {100: 50, 200: 100, 300: 200},
        process_times_fn=lambda pid: {100: 1000, 200: 1050, 300: 1100}.get(pid),
        process_image_fn=lambda pid: {
            100: str(real_py),
            200: str(launcher_py),
            300: str(real_py),
        }.get(pid),
        sys_prefix=str(venv_dir),
        sys_base_prefix=str(alias_base),
        sys_executable=str(scripts_dir / "python.exe"),
        sys_base_executable=str(alias_base / "python.exe"),
        in_job_fn=lambda: True,
    )
    assert ok is True, diag
    assert diag["mode"] == "windows_venv_shim_single_hop"

    ok_imp, diag_imp = check_canonical_owner_pid(
        os_name="nt",
        env={"SO101_OWNER_PID": "100"},
        current_pid=300,
        parent_pid=200,
        ppid_map_fn=lambda: {100: 50, 200: 100, 300: 200},
        process_times_fn=lambda pid: {100: 1000, 200: 1050, 300: 1100}.get(pid),
        process_image_fn=lambda pid: {
            100: str(real_py),
            200: str(launcher_py),
            300: str(impostor_py),
        }.get(pid),
        sys_prefix=str(venv_dir),
        sys_base_prefix=str(alias_base),
        sys_executable=str(scripts_dir / "python.exe"),
        sys_base_executable=str(alias_base / "python.exe"),
        in_job_fn=lambda: True,
    )
    assert ok_imp is False, diag_imp
    assert diag_imp["reason"] == "worker_image_not_python_in_venv_or_base_prefix"
