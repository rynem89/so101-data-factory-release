#!/usr/bin/env python3
"""CPU-safe environment, OS/driver, dependency, asset SHA-256, and manifest integrity check."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import (
    ASSET_MANIFEST_JSON_PATH,
    REPO_ROOT,
    resolve_robot_usd_path,
)
from bimanual_so101.data.clean100_manifest import (
    load_clean100_manifest,
    load_clean100_sha256_manifest,
    sha256_file,
    verify_seed_splits_disjoint,
)

CHECKED_PACKAGES = (
    "numpy",
    "scipy",
    "pyarrow",
    "torch",
    "torchvision",
    "isaaclab",
    "newton",
    "ovphysx",
    "ovrtx",
    "lerobot",
    "diffusers",
    "safetensors",
    "av",
)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_ver(text: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in text.strip().split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        nums.append(int(digits))
    return tuple(nums)


def check_windows_driver_kb5074109(driver_version: str | None) -> dict[str, Any]:
    """Check NVIDIA driver against Windows 11 KB5074109 Vulkan advisory (R580 >= 582.41 or R595 >= 595.97)."""
    if not driver_version:
        return {"checked": False, "ok": None, "note": "No NVIDIA driver detected (CPU-only mode OK)."}
    v = _parse_ver(driver_version)
    if len(v) < 2:
        return {"checked": False, "ok": None, "driver_version": driver_version, "note": "Unrecognized driver format."}
    major, minor = v[0], v[1]
    if major >= 595:
        ok = (major, minor) >= (595, 97)
    elif major >= 580:
        ok = (major, minor) >= (582, 41)
    else:
        ok = False
    return {
        "checked": True,
        "driver_version": driver_version,
        "ok": ok,
        "requirement": "R580 >= 582.41 or R595 >= 595.97 (Windows 11 KB5074109 Vulkan fix)",
        "note": "Meets advisory minimum." if ok else "Update NVIDIA driver to R580 >= 582.41 or R595 >= 595.97 for OVRTX Vulkan stability on Windows 11.",
    }


def _probe_nvidia_driver() -> tuple[str | None, str | None, int | None]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None, None
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None, None
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",", 2)]
        drv = parts[0] if len(parts) > 0 else None
        name = parts[1] if len(parts) > 1 else None
        mem = int(float(parts[2])) if len(parts) > 2 else None
        return drv, name, mem
    except Exception:
        return None, None, None


def _check_windows_long_paths() -> bool | None:
    """Return Windows LongPathsEnabled registry flag (None on non-Windows hosts)."""
    if platform.system().lower() != "windows":
        return None
    try:
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            val, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
            return bool(int(val) == 1)
    except OSError:
        return None


def _detect_windows_ffmpeg_shared_dlls(
    ffmpeg_path: str | None,
    *,
    is_windows: bool | None = None,
    env_path: str | None = None,
) -> dict[str, Any]:
    """Check for FFmpeg 4–9 Full Shared DLLs required by upstream TorchCodec on Windows."""
    win = (platform.system().lower() == "windows") if is_windows is None else bool(is_windows)
    if not win:
        return {"checked": False, "shared_dlls_found": None, "note": "Non-Windows host."}
    search_dirs: list[Path] = []
    if ffmpeg_path:
        search_dirs.append(Path(ffmpeg_path).resolve().parent)
    raw_path = os.environ.get("PATH", "") if env_path is None else env_path
    for entry in raw_path.split(";"):
        e = entry.strip().strip('"')
        if e:
            search_dirs.append(Path(e))
    prefixes = ("avcodec-", "avformat-", "avutil-")
    found: dict[str, str] = {}
    seen: set[Path] = set()
    for d in search_dirs:
        if d in seen or not d.is_dir():
            continue
        seen.add(d)
        for prefix in prefixes:
            if prefix in found:
                continue
            matches = sorted(d.glob(f"{prefix}*.dll"))
            if matches:
                found[prefix.rstrip("-")] = str(matches[0])
    ok = all(k in found for k in ("avcodec", "avformat", "avutil"))
    return {
        "checked": True,
        "shared_dlls_found": ok,
        "shared_dlls": found,
        "note": (
            "FFmpeg shared DLLs detected (compatible with TorchCodec)."
            if ok
            else "Missing FFmpeg 4-9 Full Shared DLLs (avcodec-*.dll, avformat-*.dll, avutil-*.dll) on PATH. "
            "Install FFmpeg Full Shared (not Essentials) for TorchCodec, or train with --video-backend pyav."
        ),
    }


def _check_ffmpeg_and_video_io() -> dict[str, Any]:
    """Run a tiny synthetic 480x480@20fps H.264 encode+decode check + Windows DLL probe."""
    is_win = platform.system().lower() == "windows"
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    dll_info = _detect_windows_ffmpeg_shared_dlls(ffmpeg_bin, is_windows=is_win)
    out: dict[str, Any] = {
        "ffmpeg_path": ffmpeg_bin,
        "ffprobe_path": ffprobe_bin,
        "windows_shared_dlls": dll_info if is_win else None,
        "encode_ok": False,
        "decode_ffmpeg_ok": False,
        "decode_pyav_ok": None,
        "decode_torchcodec_ok": None,
        "recommended_video_backend": None,
    }
    if not ffmpeg_bin:
        out["note"] = "ffmpeg not found on PATH."
        return out
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "probe_480x480_20.mp4"
        enc_cmd = [
            ffmpeg_bin, "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=480x480:rate=20:duration=0.2",
            "-frames:v", "4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(mp4),
        ]
        try:
            enc = subprocess.run(enc_cmd, capture_output=True, text=True, timeout=15.0, check=False)
            out["encode_ok"] = enc.returncode == 0 and mp4.is_file() and mp4.stat().st_size > 0
            if not out["encode_ok"]:
                out["encode_error"] = (enc.stderr or enc.stdout or "").strip()[-200:]
                return out
            dec_cmd = [
                ffmpeg_bin, "-v", "error", "-nostdin", "-threads", "1",
                "-i", str(mp4), "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
            ]
            dec = subprocess.run(dec_cmd, capture_output=True, timeout=15.0, check=False)
            expected_bytes = 4 * 480 * 480 * 3
            out["decode_ffmpeg_ok"] = dec.returncode == 0 and len(dec.stdout) == expected_bytes
        except (subprocess.TimeoutExpired, OSError) as exc:
            out["encode_error"] = f"{type(exc).__name__}: {exc}"
            return out

        # Optional PyAV probe (explicitly release references before TemporaryDirectory exit)
        container = None
        try:
            import av  # type: ignore[import-not-found]

            container = av.open(str(mp4))
            n_frames = sum(1 for _ in container.decode(video=0))
            out["decode_pyav_ok"] = (n_frames == 4)
        except ImportError:
            out["decode_pyav_ok"] = None
        except Exception as exc:  # noqa: BLE001
            out["decode_pyav_ok"] = False
            out["decode_pyav_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
                del container
            gc.collect()

        # Optional TorchCodec probe (release decoder/batch + GC before unlink to prevent WinError 32)
        decoder = None
        batch = None
        try:
            from torchcodec.decoders import VideoDecoder  # type: ignore[import-not-found]

            decoder = VideoDecoder(str(mp4))
            batch = decoder.get_frames_in_range(0, 4)
            out["decode_torchcodec_ok"] = int(batch.data.shape[0]) == 4
        except ImportError:
            out["decode_torchcodec_ok"] = None
        except Exception as exc:  # noqa: BLE001
            out["decode_torchcodec_ok"] = False
            out["decode_torchcodec_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if batch is not None:
                del batch
            if decoder is not None:
                del decoder
            gc.collect()

    if out["decode_torchcodec_ok"] is True:
        out["recommended_video_backend"] = "torchcodec"
    elif out["decode_pyav_ok"] is True:
        out["recommended_video_backend"] = "pyav"
    else:
        out["recommended_video_backend"] = None
        out["decoder_note"] = (
            "Neither torchcodec nor PyAV is installed in this Python environment "
            "(expected in CPU-only .venv-cpu; install video decoders inside .venv-train)."
        )
    return out


def _probe_host_ram_gib() -> float | None:
    try:
        from bimanual_so101.sim.gpu_guard import read_host_available_ram_gib

        return round(read_host_available_ram_gib(), 2)
    except Exception:
        return None


def run_check(*, strict_assets: bool = False) -> dict[str, Any]:
    asset_manifest = json.loads(ASSET_MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
    bundled_checks = []
    bundled_ok = True
    for entry in asset_manifest["bundled_assets"]:
        fp = REPO_ROOT / entry["path"]
        exists = fp.is_file()
        actual_sha = sha256_file(fp) if exists else None
        ok = exists and actual_sha == entry["sha256"]
        bundled_ok = bundled_ok and ok
        bundled_checks.append(
            {
                "path": entry["path"],
                "exists": exists,
                "sha256_match": ok,
                "actual_sha256": actual_sha,
            }
        )

    robot_usd_path = resolve_robot_usd_path(must_exist=False)
    robot_usd_present = robot_usd_path.is_file()
    clean100 = load_clean100_manifest()
    sha_manifest = load_clean100_sha256_manifest()
    splits = verify_seed_splits_disjoint()

    sys_name = platform.system()
    is_windows = sys_name.lower() == "windows"
    drv, gpu_name, gpu_mib = _probe_nvidia_driver()

    drv_advisory = check_windows_driver_kb5074109(drv) if is_windows else None
    video_io = _check_ffmpeg_and_video_io()
    video_ok = bool(
        video_io["encode_ok"]
        and video_io["decode_ffmpeg_ok"]
        and (video_io["decode_pyav_ok"] is not False)
        and (video_io["decode_torchcodec_ok"] is not False)
    )
    driver_ok = not (is_windows and drv_advisory is not None and drv_advisory.get("ok") is False)
    ok = bundled_ok and splits["disjoint"] and video_ok and driver_ok and (robot_usd_present or not strict_assets)
    return {
        "ok": ok,
        "python": sys.version.split()[0],
        "repo_root": str(REPO_ROOT),
        "platform": {
            "system": sys_name,
            "release": platform.release(),
            "is_windows": is_windows,
            "uv_path": shutil.which("uv"),
            "host_ram_available_gib": _probe_host_ram_gib(),
            "nvidia_driver_version": drv,
            "gpu_name": gpu_name,
            "gpu_memory_mib": gpu_mib,
            "windows_kb5074109_vulkan_advisory": drv_advisory,
            "windows_long_paths_enabled": _check_windows_long_paths() if is_windows else None,
        },
        "packages": {name: _pkg_version(name) for name in CHECKED_PACKAGES},
        "video_io": video_io,
        "bundled_assets": bundled_checks,
        "external_robot_usd": {
            "expected_path": str(robot_usd_path.relative_to(REPO_ROOT))
            if robot_usd_path.is_relative_to(REPO_ROOT)
            else "<custom-path>",
            "present": robot_usd_present,
            "note": (
                "Present locally."
                if robot_usd_present
                else "Not present (expected on CPU-only checkouts; see scripts/prepare_robot_assets.py)."
            ),
        },
        "clean100_manifest": {
            "total_episodes": clean100["total_episodes"],
            "total_frames": clean100["total_frames"],
            "sha256_entries": len(sha_manifest),
        },
        "seed_splits": splits,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-assets", action="store_true", help="Fail if external local robot USD is absent.")
    args = parser.parse_args(argv)
    report = run_check(strict_assets=bool(args.strict_assets))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
