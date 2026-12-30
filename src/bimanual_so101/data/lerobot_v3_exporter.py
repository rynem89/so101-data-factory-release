"""4-category separated LeRobotDataset v3.0 exporter for Newton OptiX rollouts.

Writes each canonical category into its own isolated directory:
``<export_root>/<category>/lerobot_v3_dataset/`` with official v3.0 layout:
- ``meta/info.json`` (``codebase_version = "v3.0"``, ``fps = 20``)
- ``meta/tasks.parquet`` (STRICTLY Parquet via ``pyarrow`` — NEVER ``meta/tasks.jsonl``!)
- ``meta/stats.json``
- ``meta/episodes/chunk-000/file-000.parquet``
- ``data/chunk-000/file-000.parquet`` with ``observation.state`` (12D),
  ``observation.state_deployable_36d`` (36D), ``action`` (12D),
  ``action.delta_norm_12`` (12D), ``episode_index``, ``frame_index``,
  ``timestamp``, ``task_index``
- ``videos/observation.images.<cam>/chunk-000/file-000.mp4`` via ``ffmpeg``
  (with clean stub fallback if ``ffmpeg`` is absent during CPU tests).
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "nominal",
    "workspace_randomized",
    "cluttered_distractors",
    "recovery_dagger",
)
CANONICAL_FPS: int = 20
CANONICAL_ACTION_WIDTH: int = 12
CANONICAL_DEPLOYABLE_STATE_WIDTH: int = 36
DEFAULT_CAMERA_KEYS: tuple[str, ...] = ("overview_ego", "overview_exo", "left_wrist", "right_wrist")
PROJECT1_CAMERA_KEYS: tuple[str, ...] = ("overview", "left_wrist", "right_wrist")
CANONICAL_JOINT_ORDER: tuple[str, ...] = (
    "left_joint_0",
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_gripper_0",
    "right_joint_0",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_gripper_0",
)
DEFAULT_TASK_PROMPT: str = (
    "Pick up the cube with the left arm, hand it over in mid-air to the right arm, "
    "place it in the basket, and return both arms to home."
)


def find_video_backend() -> str | None:
    """Return ``'ffmpeg'``, ``'gstreamer'``, or ``None`` if no encoder binary is on PATH."""
    if shutil.which("ffmpeg") is not None:
        return "ffmpeg"
    if shutil.which("gst-launch-1.0") is not None:
        return "gstreamer"
    return None


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
        _fsync_dir(out_path.parent)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return out_path


def _atomic_write_json(path: str | os.PathLike[str], payload: Any) -> Path:
    return _atomic_write_bytes(path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


class StreamingMP4Writer:
    """H.264 yuv420p streaming MP4 writer with clean stub fallback when ffmpeg is absent."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        width: int,
        height: int,
        fps: int = CANONICAL_FPS,
        crf: int = 18,
        gop: int = 20,
        backend: str | None = None,
        allow_stub: bool = True,
        threads: int | None = None,
        queue_depth: int = 0,
    ) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.crf = int(crf)
        self.gop = int(gop)
        if threads is not None and (type(threads) is not int or threads < 1):
            raise ValueError(f"threads must be a strict int >= 1 or None, got {threads!r}")
        self.threads = int(threads) if threads is not None else None
        if type(queue_depth) is not int or not (0 <= queue_depth <= 64):
            raise ValueError(f"queue_depth must be a strict int in [0, 64], got {queue_depth!r}")
        self.queue_depth = int(queue_depth)
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError("width, height, and fps must be positive")
        detected = backend if backend is not None else find_video_backend()
        if detected is None:
            if not allow_stub:
                raise RuntimeError("No video encoder found: need 'ffmpeg' or 'gst-launch-1.0' on PATH")
            detected = "stub"
        self.backend = detected
        self.is_stub = self.backend == "stub"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.path.parent / f".{self.path.name}.{os.getpid()}.tmp.mp4"
        if self.tmp_path.exists():
            self.tmp_path.unlink()
        self.frame_count = 0
        self.closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._frame_queue: queue.Queue[bytes | None] | None = None
        self._writer_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_chunks: list[bytes] = []
        self._stderr_bytes: int = 0
        self._writer_error: BaseException | None = None
        self._stop_event = threading.Event()
        self._io_timeout_s: float = 60.0
        if not self.is_stub:
            try:
                self._proc = subprocess.Popen(
                    self._build_cmd(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self._stderr_thread = threading.Thread(
                    target=self._drain_stderr,
                    name="so101_mp4_stderr",
                    daemon=True,
                )
                self._stderr_thread.start()
                if self.queue_depth > 0:
                    self._frame_queue = queue.Queue(maxsize=self.queue_depth)
                    self._writer_thread = threading.Thread(
                        target=self._drain_queue,
                        name="so101_mp4_feeder",
                        daemon=True,
                    )
                    self._writer_thread.start()
            except BaseException:
                self.closed = True
                self._safe_abort_proc_and_threads()
                raise

    def _drain_stderr(self) -> None:
        assert self._proc is not None
        stream = self._proc.stderr
        if stream is None:
            return
        max_bytes = 1 << 20
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                if self._stderr_bytes < max_bytes:
                    keep = chunk[: max_bytes - self._stderr_bytes]
                    self._stderr_chunks.append(keep)
                    self._stderr_bytes += len(keep)
        except Exception:
            pass

    def _safe_abort_proc_and_threads(self) -> None:
        """Abort subprocess first so any blocked stdin.write() unblocks immediately, then join & close."""
        self._stop_event.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        if self._writer_thread is not None and self._writer_thread.is_alive():
            try:
                self._writer_thread.join(timeout=2)
            except Exception:
                pass
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            try:
                self._stderr_thread.join(timeout=2)
            except Exception:
                pass
        if proc is not None:
            if proc.stdin is not None and (self._writer_thread is None or not self._writer_thread.is_alive()):
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.stderr is not None and (self._stderr_thread is None or not self._stderr_thread.is_alive()):
                try:
                    proc.stderr.close()
                except Exception:
                    pass
        try:
            if self.tmp_path.exists():
                self.tmp_path.unlink()
        except OSError:
            pass

    def _drain_queue(self) -> None:
        assert self._frame_queue is not None
        assert self._proc is not None
        assert self._proc.stdin is not None
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._frame_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                self._proc.stdin.write(item)
        except BaseException as exc:
            self._writer_error = exc
            self._stop_event.set()

    def _build_cmd(self) -> list[str]:
        if self.backend == "ffmpeg":
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                str(self.fps),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(self.crf),
                "-g",
                str(self.gop),
                "-bf",
                "0",
            ]
            if self.threads is not None and self.threads > 0:
                cmd.extend(["-threads", str(self.threads)])
            cmd.extend(
                [
                    "-movflags",
                    "+faststart",
                    "-video_track_timescale",
                    "20000",
                    str(self.tmp_path),
                ]
            )
            return cmd
        if self.backend == "gstreamer":
            return [
                "gst-launch-1.0",
                "-q",
                "fdsrc",
                "fd=0",
                "!",
                "rawvideoparse",
                "format=rgb",
                f"width={self.width}",
                f"height={self.height}",
                f"framerate={self.fps}/1",
                "!",
                "videoconvert",
                "!",
                "video/x-raw,format=I420",
                "!",
                "x264enc",
                "pass=qual",
                f"quantizer={self.crf}",
                "bframes=0",
                f"key-int-max={self.gop}",
                "speed-preset=veryfast",
                "!",
                "video/x-h264,stream-format=avc,alignment=au",
                "!",
                "mp4mux",
                "faststart=true",
                "!",
                "filesink",
                f"location={self.tmp_path}",
            ]
        raise ValueError(f"Unsupported video backend: {self.backend!r}")

    def write_frame(self, rgb_hwc_uint8: np.ndarray) -> int:
        if self.closed:
            raise RuntimeError("StreamingMP4Writer is already closed")
        arr = np.ascontiguousarray(rgb_hwc_uint8)
        if arr.dtype != np.uint8 or arr.shape != (self.height, self.width, 3):
            raise ValueError(f"Expected ({self.height}, {self.width}, 3) uint8 RGB frame, got {arr.shape} {arr.dtype}")
        if self._proc is not None:
            payload = arr.tobytes()
            if self._frame_queue is not None:
                deadline = time.monotonic() + float(self._io_timeout_s)
                while True:
                    if self._writer_error is not None:
                        raise RuntimeError(
                            f"Async MP4 writer thread failed: {self._writer_error}"
                        ) from self._writer_error
                    if self._stop_event.is_set():
                        raise RuntimeError("Async MP4 writer thread stopped unexpectedly")
                    if self._proc.poll() is not None:
                        raise RuntimeError(f"MP4 encoder exited prematurely (rc={self._proc.returncode})")
                    if time.monotonic() >= deadline:
                        self._safe_abort_proc_and_threads()
                        raise RuntimeError("Timed out enqueueing frame into async MP4 writer")
                    try:
                        self._frame_queue.put(payload, timeout=0.05)
                        break
                    except queue.Full:
                        continue
            else:
                assert self._proc.stdin is not None
                self._proc.stdin.write(payload)
        idx = self.frame_count
        self.frame_count += 1
        return idx

    def close(self) -> dict[str, Any]:
        if self.closed:
            return {
                "path": str(self.path),
                "frame_count": self.frame_count,
                "backend": self.backend,
                "queue_depth": self.queue_depth,
                "threads": self.threads,
            }
        self.closed = True
        try:
            if self.is_stub:
                stub_payload = json.dumps(
                    {
                        "stub": True,
                        "reason": "ffmpeg_not_found",
                        "width": self.width,
                        "height": self.height,
                        "fps": self.fps,
                        "frame_count": self.frame_count,
                    }
                ).encode("utf-8")
                _atomic_write_bytes(self.path, stub_payload)
            else:
                assert self._proc is not None
                if self._frame_queue is not None and self._writer_thread is not None:
                    deadline = time.monotonic() + float(self._io_timeout_s)
                    enqueued_sentinel = False
                    proc_exited = False
                    while self._writer_thread.is_alive() and not self._stop_event.is_set():
                        if self._proc.poll() is not None:
                            proc_exited = True
                            self._stop_event.set()
                            break
                        if time.monotonic() >= deadline:
                            raise RuntimeError("Async MP4 writer thread timed out waiting to enqueue sentinel")
                        try:
                            self._frame_queue.put(None, timeout=0.05)
                            enqueued_sentinel = True
                            break
                        except queue.Full:
                            continue
                    if proc_exited:
                        self._writer_thread.join(timeout=2.0)
                    elif enqueued_sentinel or not self._writer_thread.is_alive():
                        rem = max(0.1, deadline - time.monotonic())
                        self._writer_thread.join(timeout=rem)
                    if self._writer_thread.is_alive():
                        raise RuntimeError("Async MP4 writer thread timed out draining frame queue")
                    if self._writer_error is not None:
                        raise RuntimeError(
                            f"Async MP4 writer thread failed: {self._writer_error}"
                        ) from self._writer_error
                    has_unencoded_frame = False
                    while True:
                        try:
                            item = self._frame_queue.get_nowait()
                        except queue.Empty:
                            break
                        if item is not None:
                            has_unencoded_frame = True
                    if has_unencoded_frame:
                        raise RuntimeError(
                            "MP4 encoder exited prematurely with unencoded frames remaining in queue"
                        )
                if self._proc.stdin is not None:
                    try:
                        self._proc.stdin.close()
                    except BrokenPipeError:
                        pass
                rc = self._proc.wait(timeout=float(self._io_timeout_s))
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=5)
                if self._proc.stderr is not None and (
                    self._stderr_thread is None or not self._stderr_thread.is_alive()
                ):
                    try:
                        self._proc.stderr.close()
                    except Exception:
                        pass
                err = b"".join(self._stderr_chunks).decode("utf-8", errors="replace")
                if rc != 0:
                    raise RuntimeError(f"MP4 encoder failed (rc={rc}): {err}")
                if not self.tmp_path.is_file() or self.tmp_path.stat().st_size == 0:
                    raise RuntimeError(f"Encoder produced empty output: {self.tmp_path}")
                os.replace(self.tmp_path, self.path)
                _fsync_dir(self.path.parent)
        except BaseException:
            self._safe_abort_proc_and_threads()
            raise
        return {
            "path": str(self.path),
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "backend": self.backend,
            "queue_depth": self.queue_depth,
            "threads": self.threads,
            "bytes": self.path.stat().st_size,
        }

    def __enter__(self) -> StreamingMP4Writer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self.closed = True
            self._safe_abort_proc_and_threads()


def _parse_mp4_boxes(buf: bytes) -> dict[str, Any]:
    info: dict[str, Any] = {
        "timescale": None,
        "duration": None,
        "sample_count": None,
        "codec": None,
        "width": None,
        "height": None,
        "stts": [],
        "ctts_present": False,
        "elst_media_times": [],
    }

    def walk(start: int, end: int) -> None:
        pos = start
        while pos + 8 <= end:
            sz, typ = struct.unpack(">I4s", buf[pos : pos + 8])
            if sz == 0:
                sz = end - pos
            if sz < 8 or pos + sz > end:
                break
            name = typ.decode("latin1")
            if name in ("moov", "trak", "mdia", "minf", "stbl", "edts"):
                walk(pos + 8, pos + sz)
            elif name == "mdhd":
                ver = buf[pos + 8]
                if ver == 0:
                    ts, dur = struct.unpack(">II", buf[pos + 20 : pos + 28])
                else:
                    ts, dur = struct.unpack(">IQ", buf[pos + 28 : pos + 40])
                info["timescale"] = int(ts)
                info["duration"] = int(dur)
            elif name == "stts":
                cnt = struct.unpack(">I", buf[pos + 12 : pos + 16])[0]
                info["stts"] = [struct.unpack(">II", buf[pos + 16 + 8 * i : pos + 24 + 8 * i]) for i in range(cnt)]
            elif name == "ctts":
                info["ctts_present"] = True
            elif name == "elst":
                ver = buf[pos + 8]
                cnt = struct.unpack(">I", buf[pos + 12 : pos + 16])[0]
                for i in range(cnt):
                    if ver == 0:
                        _, media_time, _ = struct.unpack(">IiI", buf[pos + 16 + 12 * i : pos + 28 + 12 * i])
                    else:
                        _, media_time, _ = struct.unpack(">QqI", buf[pos + 16 + 20 * i : pos + 36 + 20 * i])
                    info["elst_media_times"].append(int(media_time))
            elif name == "stsz":
                _, sample_cnt = struct.unpack(">II", buf[pos + 12 : pos + 20])
                info["sample_count"] = int(sample_cnt)
            elif name == "stsd":
                info["codec"] = buf[pos + 20 : pos + 24].decode("latin1", errors="replace")
                info["width"], info["height"] = struct.unpack(">HH", buf[pos + 48 : pos + 52])
            pos += sz

    walk(0, len(buf))
    return info


def verify_mp4_container(
    path: str | os.PathLike[str],
    expected_frames: int | None,
    expected_width: int,
    expected_height: int,
    expected_fps: int = CANONICAL_FPS,
    pts_tolerance_s: float = 1e-4,
) -> dict[str, Any]:
    """Verify H.264 MP4 container atoms and PTS0 cadence alignment."""
    mp4_path = Path(path)
    if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty MP4: {mp4_path}")
    atoms = _parse_mp4_boxes(mp4_path.read_bytes())
    if atoms["codec"] != "avc1":
        raise ValueError(f"Expected avc1 H.264 codec, got {atoms['codec']!r}")
    if atoms["width"] != expected_width or atoms["height"] != expected_height:
        raise ValueError(f"MP4 dims {atoms['width']}x{atoms['height']} != {expected_width}x{expected_height}")
    if atoms["ctts_present"]:
        raise ValueError("Unexpected ctts box (B-frames / PTS shift present)")
    if any(mt != 0 for mt in atoms["elst_media_times"]):
        raise ValueError(f"Non-zero elst media_time (PTS0 shift): {atoms['elst_media_times']}")
    ts = atoms["timescale"]
    if not ts or ts <= 0:
        raise ValueError(f"Invalid MP4 timescale: {ts}")
    pts_list: list[float] = []
    cur = 0
    for count, delta in atoms["stts"]:
        for _ in range(count):
            pts_list.append(cur / float(ts))
            cur += int(delta)
    sample_count = int(atoms["sample_count"] or 0)
    if expected_frames is not None and sample_count != int(expected_frames):
        raise ValueError(f"MP4 sample_count {sample_count} != expected {expected_frames}")
    if len(pts_list) != sample_count or sample_count == 0:
        raise ValueError(f"stts count {len(pts_list)} != sample_count {sample_count}")
    pts0 = pts_list[0]
    if abs(pts0) > pts_tolerance_s:
        raise ValueError(f"PTS0 alignment failed: pts0={pts0} > {pts_tolerance_s}")
    max_pts_err = max(abs(pts_list[k] - (k / float(expected_fps) + pts0)) for k in range(sample_count))
    if max_pts_err > pts_tolerance_s:
        raise ValueError(f"PTS cadence drift {max_pts_err:.6f}s > {pts_tolerance_s}s")
    return {
        "path": str(mp4_path),
        "codec": atoms["codec"],
        "width": atoms["width"],
        "height": atoms["height"],
        "sample_count": sample_count,
        "pts0_s": float(pts0),
        "max_pts_err_s": float(max_pts_err),
    }


def _compute_vec_stats(arr: np.ndarray) -> dict[str, Any]:
    return {
        "min": np.min(arr, axis=0).tolist(),
        "max": np.max(arr, axis=0).tolist(),
        "mean": np.mean(arr, axis=0, dtype=np.float64).tolist(),
        "std": np.std(arr, axis=0, dtype=np.float64).tolist(),
        "count": [int(arr.shape[0])],
        "q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "q10": np.quantile(arr, 0.10, axis=0).tolist(),
        "q50": np.quantile(arr, 0.50, axis=0).tolist(),
        "q90": np.quantile(arr, 0.90, axis=0).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).tolist(),
    }


def _compute_rgb_stats(frames_list: Sequence[np.ndarray]) -> dict[str, Any]:
    arr = np.concatenate([f.astype(np.float32) / 255.0 for f in frames_list], axis=0)
    flat = arr.reshape(-1, 3)
    if flat.shape[0] > 65_536:
        step = max(1, flat.shape[0] // 65_536)
        flat_q = flat[::step]
    else:
        flat_q = flat

    def _to_3x1x1(vec: np.ndarray) -> list[Any]:
        return np.asarray(vec, dtype=np.float32).reshape(3, 1, 1).tolist()

    return {
        "min": _to_3x1x1(np.min(flat, axis=0)),
        "max": _to_3x1x1(np.max(flat, axis=0)),
        "mean": _to_3x1x1(np.mean(flat, axis=0, dtype=np.float64)),
        "std": _to_3x1x1(np.std(flat, axis=0, dtype=np.float64)),
        "count": [int(arr.shape[0])],
        "q01": _to_3x1x1(np.quantile(flat_q, 0.01, axis=0)),
        "q10": _to_3x1x1(np.quantile(flat_q, 0.10, axis=0)),
        "q50": _to_3x1x1(np.quantile(flat_q, 0.50, axis=0)),
        "q90": _to_3x1x1(np.quantile(flat_q, 0.90, axis=0)),
        "q99": _to_3x1x1(np.quantile(flat_q, 0.99, axis=0)),
    }


def _validate_category(category: str) -> str:
    cat = str(category)
    if cat not in CANONICAL_CATEGORIES:
        raise ValueError(f"Unknown dataset category {cat!r}; expected one of {CANONICAL_CATEGORIES}")
    return cat


def _resolve_camera_keys(episodes: Sequence[Mapping[str, Any]], camera_keys: Sequence[str] | None) -> tuple[str, ...]:
    if camera_keys is not None:
        return tuple(str(c) for c in camera_keys)
    first = episodes[0]
    if "video_paths" in first and isinstance(first["video_paths"], Mapping):
        return tuple(str(c) for c in first["video_paths"])
    if first.get("steps") and "images" in first["steps"][0]:
        return tuple(str(c) for c in first["steps"][0]["images"])
    return DEFAULT_CAMERA_KEYS


def _write_tasks_parquet(path: Path, tasks: Sequence[str]) -> None:
    """Write ``meta/tasks.parquet`` strictly via ``pyarrow`` with string index ``task``."""
    task_indices = pa.array(list(range(len(tasks))), type=pa.int64())
    task_names = pa.array([str(t) for t in tasks], type=pa.string())
    table = pa.table({"task_index": task_indices, "task": task_names})
    pandas_meta = {
        "index_columns": ["task"],
        "column_indexes": [],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {"name": "task", "field_name": "task", "pandas_type": "unicode", "numpy_type": "object", "metadata": None},
        ],
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.0.0",
    }
    schema_meta = {b"pandas": json.dumps(pandas_meta).encode("utf-8")}
    table = table.replace_schema_metadata(schema_meta)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _extract_step_vec(step: Mapping[str, Any], keys: Sequence[str], width: int, label: str) -> list[float]:
    for key in keys:
        if key in step:
            arr = np.asarray(step[key], dtype=np.float32).reshape(-1)
            if arr.shape != (width,) or not np.isfinite(arr).all():
                raise ValueError(f"{label} ({key}) must be finite width-{width}, got {arr.shape}")
            return [float(x) for x in arr]
    raise KeyError(f"Step missing {label}; tried keys {list(keys)}")


def export_lerobot_v3_category(
    episodes: Sequence[Mapping[str, Any]],
    export_root: str | os.PathLike[str],
    category: str,
    *,
    fps: int = CANONICAL_FPS,
    task_prompt: str = DEFAULT_TASK_PROMPT,
    camera_keys: Sequence[str] | None = None,
    joint_order: Sequence[str] = CANONICAL_JOINT_ORDER,
    require_accepted: bool = True,
    video_backend: str | None = None,
    allow_video_stub: bool = True,
) -> dict[str, Any]:
    """Export episodes into ``<export_root>/<category>/lerobot_v3_dataset/``."""
    cat = _validate_category(category)
    if not episodes:
        raise ValueError(f"Cannot export empty episode list for category {cat!r}")
    if require_accepted:
        rejected = [
            ep.get("episode_index", idx) for idx, ep in enumerate(episodes) if not bool(ep.get("accepted", True))
        ]
        if rejected:
            raise ValueError(f"Refusing to export unaccepted episodes in {cat!r}: {rejected}")

    out_root = Path(export_root) / cat / "lerobot_v3_dataset"
    meta_dir = out_root / "meta"
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    data_dir = out_root / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ep_meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Strictly forbid legacy v2.1 meta/tasks.jsonl
    legacy_tasks = meta_dir / "tasks.jsonl"
    if legacy_tasks.exists():
        legacy_tasks.unlink()

    cam_keys = _resolve_camera_keys(episodes, camera_keys)
    tasks_seen: list[str] = []
    for ep in episodes:
        t = str(ep.get("task_prompt") or ep.get("task_name") or task_prompt).strip() or task_prompt
        if t not in tasks_seen:
            tasks_seen.append(t)

    # 1. meta/tasks.parquet (STRICTLY Parquet via pyarrow)
    tasks_pq = meta_dir / "tasks.parquet"
    _write_tasks_parquet(tasks_pq, tasks_seen)

    # 2. Gather rows and encode/copy videos
    ts_col: list[float] = []
    frame_idx_col: list[int] = []
    ep_idx_col: list[int] = []
    global_idx_col: list[int] = []
    task_idx_col: list[int] = []
    obs_state_12_col: list[list[float]] = []
    obs_state_36_col: list[list[float]] = []
    action_12_col: list[list[float]] = []
    action_delta_12_col: list[list[float]] = []
    ep_rows: list[dict[str, Any]] = []
    cam_specs: dict[str, dict[str, int]] = {}
    cam_rgb_samples: dict[str, list[np.ndarray]] = {cam: [] for cam in cam_keys}
    used_backends: set[str] = set()

    global_cursor = 0
    for ep_pos, ep in enumerate(episodes):
        steps = ep.get("steps") or []
        if not steps:
            raise ValueError(f"Episode {ep_pos} in category {cat!r} has 0 steps")
        ep_len = len(steps)
        ep_task = str(ep.get("task_prompt") or ep.get("task_name") or task_prompt).strip() or task_prompt
        task_idx = tasks_seen.index(ep_task)

        for local_i, st in enumerate(steps):
            ts_col.append(float(local_i) / float(fps))
            frame_idx_col.append(local_i)
            ep_idx_col.append(ep_pos)
            global_idx_col.append(global_cursor + local_i)
            task_idx_col.append(task_idx)
            obs_state_12_col.append(
                _extract_step_vec(
                    st, ("observation.state", "q_measured_12"), CANONICAL_ACTION_WIDTH, "observation.state"
                )
            )
            obs_state_36_col.append(
                _extract_step_vec(
                    st,
                    ("observation.state_deployable_36d", "obs_deployable_36d"),
                    CANONICAL_DEPLOYABLE_STATE_WIDTH,
                    "observation.state_deployable_36d",
                )
            )
            action_12_col.append(
                _extract_step_vec(st, ("action", "q_held_target_12"), CANONICAL_ACTION_WIDTH, "action")
            )
            action_delta_12_col.append(
                _extract_step_vec(
                    st, ("action.delta_norm_12", "action_delta_norm_12"), CANONICAL_ACTION_WIDTH, "action.delta_norm_12"
                )
            )

        ep_row: dict[str, Any] = {
            "episode_index": ep_pos,
            "tasks": [ep_task],
            "length": ep_len,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": global_cursor,
            "dataset_to_index": global_cursor + ep_len,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        src_video_paths = ep.get("video_paths") if isinstance(ep.get("video_paths"), Mapping) else None
        for cam in cam_keys:
            vk = f"observation.images.{cam}"
            vid_dir = out_root / "videos" / vk / "chunk-000"
            vid_dir.mkdir(parents=True, exist_ok=True)
            dst_mp4 = vid_dir / f"file-{ep_pos:03d}.mp4"
            if src_video_paths and cam in src_video_paths:
                src_mp4 = Path(src_video_paths[cam])
                shutil.copy2(src_mp4, dst_mp4)
                used_backends.add("copied_mp4")
                spec = (ep.get("camera_specs") or {}).get(cam, {})
                w = int(spec.get("width", 480))
                h = int(spec.get("height", 480))
                cam_specs[cam] = {"width": w, "height": h}
                cam_rgb_samples[cam].append(np.zeros((1, h, w, 3), dtype=np.uint8))
            elif "images" in steps[0] and cam in steps[0]["images"]:
                frames: list[np.ndarray] = []
                ref_shape: tuple[int, int, int] | None = None
                for st_i, st in enumerate(steps):
                    imgs = st.get("images")
                    if not isinstance(imgs, Mapping) or cam not in imgs:
                        raise ValueError(
                            f"Episode {ep_pos} in {cat!r} step {st_i} missing synchronized frame for camera {cam!r}"
                        )
                    fr = np.asarray(imgs[cam], dtype=np.uint8)
                    if fr.ndim != 3 or fr.shape[2] != 3 or fr.shape[0] <= 0 or fr.shape[1] <= 0:
                        raise ValueError(
                            f"Episode {ep_pos} in {cat!r} step {st_i} invalid RGB frame for {cam!r}: {fr.shape}"
                        )
                    if ref_shape is None:
                        ref_shape = (int(fr.shape[0]), int(fr.shape[1]), 3)
                    elif (int(fr.shape[0]), int(fr.shape[1]), 3) != ref_shape:
                        raise ValueError(
                            f"Episode {ep_pos} in {cat!r} step {st_i} shape {fr.shape} != {ref_shape} for {cam!r}"
                        )
                    frames.append(fr)
                h, w, _ = frames[0].shape
                cam_specs[cam] = {"width": int(w), "height": int(h)}
                with StreamingMP4Writer(
                    dst_mp4,
                    width=int(w),
                    height=int(h),
                    fps=int(fps),
                    backend=video_backend,
                    allow_stub=allow_video_stub,
                ) as writer:
                    for fr in frames:
                        writer.write_frame(fr)
                used_backends.add(writer.backend)
                sample_idx = np.unique(np.linspace(0, len(frames) - 1, min(len(frames), 8), dtype=int))
                cam_rgb_samples[cam].append(np.stack([frames[int(i)] for i in sample_idx], axis=0))
            else:
                if not allow_video_stub:
                    raise ValueError(
                        f"Episode {ep_pos} in {cat!r} is missing real RGB frames for camera {cam!r} "
                        "(allow_video_stub=False)"
                    )
                # No frames provided (e.g., synthetic metadata test): emit honest stub.
                spec = (ep.get("camera_specs") or {}).get(cam, {})
                w = int(spec.get("width", 64))
                h = int(spec.get("height", 64))
                cam_specs[cam] = {"width": w, "height": h}
                with StreamingMP4Writer(
                    dst_mp4, width=w, height=h, fps=int(fps), backend="stub", allow_stub=True
                ) as writer:
                    for _ in range(ep_len):
                        writer.write_frame(np.zeros((h, w, 3), dtype=np.uint8))
                used_backends.add("stub")
                cam_rgb_samples[cam].append(np.zeros((1, h, w, 3), dtype=np.uint8))

            ep_row[f"videos/{vk}/chunk_index"] = 0
            ep_row[f"videos/{vk}/file_index"] = ep_pos
            ep_row[f"videos/{vk}/from_timestamp"] = 0.0
            ep_row[f"videos/{vk}/to_timestamp"] = float(ep_len) / float(fps)

        ep_rows.append(ep_row)
        global_cursor += ep_len

    # 3. data/chunk-000/file-000.parquet (fixed-size lists for exact 12D and 36D shapes)
    data_table = pa.table(
        {
            "timestamp": pa.array(ts_col, type=pa.float32()),
            "frame_index": pa.array(frame_idx_col, type=pa.int64()),
            "episode_index": pa.array(ep_idx_col, type=pa.int64()),
            "index": pa.array(global_idx_col, type=pa.int64()),
            "task_index": pa.array(task_idx_col, type=pa.int64()),
            "observation.state": pa.array(obs_state_12_col, type=pa.list_(pa.float32(), CANONICAL_ACTION_WIDTH)),
            "observation.state_deployable_36d": pa.array(
                obs_state_36_col, type=pa.list_(pa.float32(), CANONICAL_DEPLOYABLE_STATE_WIDTH)
            ),
            "action": pa.array(action_12_col, type=pa.list_(pa.float32(), CANONICAL_ACTION_WIDTH)),
            "action.delta_norm_12": pa.array(action_delta_12_col, type=pa.list_(pa.float32(), CANONICAL_ACTION_WIDTH)),
        }
    )
    data_pq = data_dir / "file-000.parquet"
    pq.write_table(data_table, data_pq)

    # 4. meta/episodes/chunk-000/file-000.parquet
    ep_data: dict[str, pa.Array] = {
        "episode_index": pa.array([r["episode_index"] for r in ep_rows], type=pa.int64()),
        "tasks": pa.array([r["tasks"] for r in ep_rows], type=pa.list_(pa.string())),
        "length": pa.array([r["length"] for r in ep_rows], type=pa.int64()),
        "data/chunk_index": pa.array([r["data/chunk_index"] for r in ep_rows], type=pa.int64()),
        "data/file_index": pa.array([r["data/file_index"] for r in ep_rows], type=pa.int64()),
        "dataset_from_index": pa.array([r["dataset_from_index"] for r in ep_rows], type=pa.int64()),
        "dataset_to_index": pa.array([r["dataset_to_index"] for r in ep_rows], type=pa.int64()),
        "meta/episodes/chunk_index": pa.array([r["meta/episodes/chunk_index"] for r in ep_rows], type=pa.int64()),
        "meta/episodes/file_index": pa.array([r["meta/episodes/file_index"] for r in ep_rows], type=pa.int64()),
    }
    for cam in cam_keys:
        vk = f"observation.images.{cam}"
        ep_data[f"videos/{vk}/chunk_index"] = pa.array(
            [r[f"videos/{vk}/chunk_index"] for r in ep_rows], type=pa.int64()
        )
        ep_data[f"videos/{vk}/file_index"] = pa.array([r[f"videos/{vk}/file_index"] for r in ep_rows], type=pa.int64())
        ep_data[f"videos/{vk}/from_timestamp"] = pa.array(
            [r[f"videos/{vk}/from_timestamp"] for r in ep_rows], type=pa.float64()
        )
        ep_data[f"videos/{vk}/to_timestamp"] = pa.array(
            [r[f"videos/{vk}/to_timestamp"] for r in ep_rows], type=pa.float64()
        )
    ep_pq = ep_meta_dir / "file-000.parquet"
    pq.write_table(pa.table(ep_data), ep_pq)

    # 5. meta/info.json and meta/stats.json
    j_names = list(joint_order)
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [CANONICAL_ACTION_WIDTH], "names": j_names},
        "observation.state_deployable_36d": {
            "dtype": "float32",
            "shape": [CANONICAL_DEPLOYABLE_STATE_WIDTH],
            "names": [f"proprio_{i}" for i in range(CANONICAL_DEPLOYABLE_STATE_WIDTH)],
        },
        "action": {"dtype": "float32", "shape": [CANONICAL_ACTION_WIDTH], "names": j_names},
        "action.delta_norm_12": {"dtype": "float32", "shape": [CANONICAL_ACTION_WIDTH], "names": j_names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cam in cam_keys:
        spec = cam_specs[cam]
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": [spec["height"], spec["width"], 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": spec["height"],
                "video.width": spec["width"],
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.fps": int(fps),
                "video.channels": 3,
                "has_audio": False,
                "is_depth_map": False,
            },
        }

    info_json = {
        "codebase_version": "v3.0",
        "robot_type": "so101_bimanual",
        "category": cat,
        "total_episodes": len(episodes),
        "total_frames": global_cursor,
        "total_tasks": len(tasks_seen),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": int(fps),
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "video_backends": sorted(used_backends),
        "features": features,
    }
    _atomic_write_json(meta_dir / "info.json", info_json)

    stats_json: dict[str, Any] = {
        "observation.state": _compute_vec_stats(np.asarray(obs_state_12_col, dtype=np.float32)),
        "observation.state_deployable_36d": _compute_vec_stats(np.asarray(obs_state_36_col, dtype=np.float32)),
        "action": _compute_vec_stats(np.asarray(action_12_col, dtype=np.float32)),
        "action.delta_norm_12": _compute_vec_stats(np.asarray(action_delta_12_col, dtype=np.float32)),
    }
    for cam in cam_keys:
        stats_json[f"observation.images.{cam}"] = _compute_rgb_stats(cam_rgb_samples[cam])
    _atomic_write_json(meta_dir / "stats.json", stats_json)

    summary = {
        "category": cat,
        "output_dir": str(out_root),
        "codebase_version": "v3.0",
        "fps": int(fps),
        "total_episodes": len(episodes),
        "total_frames": global_cursor,
        "total_tasks": len(tasks_seen),
        "camera_keys": list(cam_keys),
        "video_backends": sorted(used_backends),
        "tasks_parquet_present": tasks_pq.is_file(),
        "tasks_jsonl_present": legacy_tasks.exists(),
    }
    _atomic_write_json(out_root / "export_summary.json", summary)
    return summary


def export_lerobot_v3_four_categories(
    categorized_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    export_root: str | os.PathLike[str],
    *,
    fps: int = CANONICAL_FPS,
    task_prompt: str = DEFAULT_TASK_PROMPT,
    camera_keys: Sequence[str] | None = None,
    require_accepted: bool = True,
    video_backend: str | None = None,
    allow_video_stub: bool = True,
) -> dict[str, dict[str, Any]]:
    """Export all provided canonical categories into isolated subdirectories."""
    summaries: dict[str, dict[str, Any]] = {}
    for cat in categorized_episodes:
        _validate_category(cat)
    for cat, eps in categorized_episodes.items():
        if not eps:
            continue
        summaries[cat] = export_lerobot_v3_category(
            eps,
            export_root,
            cat,
            fps=fps,
            task_prompt=task_prompt,
            camera_keys=camera_keys,
            require_accepted=require_accepted,
            video_backend=video_backend,
            allow_video_stub=allow_video_stub,
        )
    return summaries


class CategoryDatasetExporter:
    """Stateful collector that accumulates accepted rollouts per category and exports v3.0."""

    def __init__(
        self,
        export_root: str | os.PathLike[str],
        *,
        fps: int = CANONICAL_FPS,
        task_prompt: str = DEFAULT_TASK_PROMPT,
        camera_keys: Sequence[str] | None = None,
        video_backend: str | None = None,
        allow_video_stub: bool = True,
    ) -> None:
        self.export_root = Path(export_root)
        self.fps = int(fps)
        self.task_prompt = str(task_prompt)
        self.camera_keys = tuple(camera_keys) if camera_keys is not None else None
        self.video_backend = video_backend
        self.allow_video_stub = bool(allow_video_stub)
        self._buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in CANONICAL_CATEGORIES}

    def add_episode(self, category: str, episode: Mapping[str, Any]) -> None:
        cat = _validate_category(category)
        self._buckets[cat].append(dict(episode))

    def flush(self, *, require_accepted: bool = True) -> dict[str, dict[str, Any]]:
        non_empty = {c: eps for c, eps in self._buckets.items() if eps}
        return export_lerobot_v3_four_categories(
            non_empty,
            self.export_root,
            fps=self.fps,
            task_prompt=self.task_prompt,
            camera_keys=self.camera_keys,
            require_accepted=require_accepted,
            video_backend=self.video_backend,
            allow_video_stub=self.allow_video_stub,
        )


def validate_lerobot_v3_layout(dataset_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Validate an exported LeRobotDataset v3.0 directory strictly via ``pyarrow``."""
    root = Path(dataset_dir)
    meta_dir = root / "meta"
    info_path = meta_dir / "info.json"
    tasks_pq = meta_dir / "tasks.parquet"
    tasks_jsonl = meta_dir / "tasks.jsonl"
    stats_path = meta_dir / "stats.json"
    ep_pq = meta_dir / "episodes" / "chunk-000" / "file-000.parquet"
    data_pq = root / "data" / "chunk-000" / "file-000.parquet"

    if tasks_jsonl.exists():
        raise ValueError(f"Forbidden legacy file present: {tasks_jsonl}")
    for req in (info_path, tasks_pq, stats_path, ep_pq, data_pq):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required LeRobot v3.0 artifact: {req}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected codebase_version='v3.0', got {info.get('codebase_version')!r}")
    if int(info.get("fps", 0)) != CANONICAL_FPS:
        raise ValueError(f"Expected fps={CANONICAL_FPS}, got {info.get('fps')!r}")

    tasks_table = pq.read_table(tasks_pq)
    if "task_index" not in tasks_table.column_names or tasks_table.num_rows < 1:
        raise ValueError(f"Invalid tasks.parquet schema/rows: {tasks_table.column_names}, {tasks_table.num_rows}")

    data_table = pq.read_table(data_pq)
    required_cols = (
        "observation.state",
        "observation.state_deployable_36d",
        "action",
        "action.delta_norm_12",
        "episode_index",
        "frame_index",
        "timestamp",
        "task_index",
    )
    missing = [c for c in required_cols if c not in data_table.column_names]
    if missing:
        raise ValueError(f"data parquet missing required columns: {missing}")

    n = data_table.num_rows
    shapes = {
        "observation.state": np.asarray(data_table["observation.state"].to_pylist(), dtype=np.float32).shape,
        "observation.state_deployable_36d": np.asarray(
            data_table["observation.state_deployable_36d"].to_pylist(), dtype=np.float32
        ).shape,
        "action": np.asarray(data_table["action"].to_pylist(), dtype=np.float32).shape,
        "action.delta_norm_12": np.asarray(data_table["action.delta_norm_12"].to_pylist(), dtype=np.float32).shape,
    }
    if shapes["observation.state"] != (n, CANONICAL_ACTION_WIDTH):
        raise ValueError(f"Bad observation.state shape: {shapes['observation.state']}")
    if shapes["observation.state_deployable_36d"] != (n, CANONICAL_DEPLOYABLE_STATE_WIDTH):
        raise ValueError(f"Bad observation.state_deployable_36d shape: {shapes['observation.state_deployable_36d']}")
    if shapes["action"] != (n, CANONICAL_ACTION_WIDTH):
        raise ValueError(f"Bad action shape: {shapes['action']}")
    if shapes["action.delta_norm_12"] != (n, CANONICAL_ACTION_WIDTH):
        raise ValueError(f"Bad action.delta_norm_12 shape: {shapes['action.delta_norm_12']}")

    ep_table = pq.read_table(ep_pq)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    return {
        "valid": True,
        "output_dir": str(root),
        "codebase_version": info["codebase_version"],
        "fps": int(info["fps"]),
        "num_frames": n,
        "num_episodes": ep_table.num_rows,
        "num_tasks": tasks_table.num_rows,
        "shapes": {k: list(v) for k, v in shapes.items()},
        "stats_keys": sorted(stats.keys()),
        "tasks_parquet_present": True,
        "tasks_jsonl_present": False,
    }


def write_unified_lerobot_v3_from_streamed_episodes(
    out_root: str | os.PathLike[str],
    episodes: Sequence[Mapping[str, Any]],
    *,
    fps: int = CANONICAL_FPS,
    task_prompt: str = DEFAULT_TASK_PROMPT,
    camera_keys: Sequence[str] = PROJECT1_CAMERA_KEYS,
    joint_order: Sequence[str] = CANONICAL_JOINT_ORDER,
    image_hw: tuple[int, int] = (480, 480),
    rgb_samples_per_cam: Mapping[str, Sequence[np.ndarray]] | None = None,
    video_backends: Sequence[str] = ("ffmpeg",),
    category_tag: str = "unified_4cat",
    require_accepted: bool = True,
) -> dict[str, Any]:
    """Finalize a unified ``LeRobotDataset v3.0`` from pre-streamed MP4 videos and arrays.

    Avoids holding raw RGB frames for all episodes in memory. Each episode dict must provide:
    - ``states_12`` ``(T, 12)``, ``states_36`` ``(T, 36)``, ``actions_12`` ``(T, 12)``,
      ``actions_delta_12`` ``(T, 12)`` (finite float32/64)
    - ``episode_index`` (0..E-1 sequential), optional ``task_prompt``, optional ``accepted``
    - Pre-written MP4s already placed at ``<out_root>/videos/observation.images.<cam>/chunk-000/file-{ep_idx:03d}.mp4``
      (or ``video_paths[cam]`` copied if pointing elsewhere).
    - ``rgb_samples_per_cam[cam]`` MUST hold real sampled uint8 ``(K, H, W, 3)`` arrays so
      ``meta/stats.json`` stores true finite RGB stats (never fabricated all-zeros).
    """
    if not episodes:
        raise ValueError("Refusing to finalize empty unified LeRobot v3.0 dataset (0 episodes)")
    if require_accepted:
        rejected = [
            ep.get("episode_index", idx) for idx, ep in enumerate(episodes) if not bool(ep.get("accepted", True))
        ]
        if rejected:
            raise ValueError(f"Refusing to export unaccepted episodes: {rejected}")

    root = Path(out_root)
    meta_dir = root / "meta"
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    data_dir = root / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ep_meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    legacy_tasks = meta_dir / "tasks.jsonl"
    if legacy_tasks.exists():
        legacy_tasks.unlink()

    cam_keys = tuple(str(c) for c in camera_keys)
    h, w = int(image_hw[0]), int(image_hw[1])
    if rgb_samples_per_cam is None:
        raise ValueError("rgb_samples_per_cam is required so meta/stats.json contains real RGB statistics")
    for cam in cam_keys:
        if not rgb_samples_per_cam.get(cam):
            raise ValueError(f"Missing real RGB samples for camera {cam!r}")

    tasks_seen: list[str] = []
    for ep in episodes:
        t = str(ep.get("task_prompt") or task_prompt).strip() or task_prompt
        if t not in tasks_seen:
            tasks_seen.append(t)
    _write_tasks_parquet(meta_dir / "tasks.parquet", tasks_seen)

    ts_parts: list[np.ndarray] = []
    frame_idx_parts: list[np.ndarray] = []
    ep_idx_parts: list[np.ndarray] = []
    global_idx_parts: list[np.ndarray] = []
    task_idx_parts: list[np.ndarray] = []
    s12_parts: list[np.ndarray] = []
    s36_parts: list[np.ndarray] = []
    a12_parts: list[np.ndarray] = []
    ad12_parts: list[np.ndarray] = []
    ep_rows: list[dict[str, Any]] = []

    global_cursor = 0
    for ep_pos, ep in enumerate(episodes):
        ep_idx = int(ep.get("episode_index", ep_pos))
        if ep_idx != ep_pos:
            raise ValueError(f"Episode indices must be contiguous 0..E-1; got {ep_idx} at position {ep_pos}")
        s12 = np.asarray(ep["states_12"], dtype=np.float32)
        s36 = np.asarray(ep["states_36"], dtype=np.float32)
        a12 = np.asarray(ep["actions_12"], dtype=np.float32)
        ad12 = np.asarray(ep["actions_delta_12"], dtype=np.float32)
        ep_len = int(s12.shape[0])
        if ep_len <= 0:
            raise ValueError(f"Episode {ep_pos} has 0 steps")
        if s12.shape != (ep_len, CANONICAL_ACTION_WIDTH) or not np.isfinite(s12).all():
            raise ValueError(f"Episode {ep_pos} invalid states_12 shape/values: {s12.shape}")
        if s36.shape != (ep_len, CANONICAL_DEPLOYABLE_STATE_WIDTH) or not np.isfinite(s36).all():
            raise ValueError(f"Episode {ep_pos} invalid states_36 shape/values: {s36.shape}")
        if a12.shape != (ep_len, CANONICAL_ACTION_WIDTH) or not np.isfinite(a12).all():
            raise ValueError(f"Episode {ep_pos} invalid actions_12 shape/values: {a12.shape}")
        if ad12.shape != (ep_len, CANONICAL_ACTION_WIDTH) or not np.isfinite(ad12).all():
            raise ValueError(f"Episode {ep_pos} invalid actions_delta_12 shape/values: {ad12.shape}")

        ep_task = str(ep.get("task_prompt") or task_prompt).strip() or task_prompt
        task_idx = tasks_seen.index(ep_task)

        local_idx = np.arange(ep_len, dtype=np.int64)
        ts_parts.append(local_idx.astype(np.float32) / float(fps))
        frame_idx_parts.append(local_idx)
        ep_idx_parts.append(np.full(ep_len, ep_pos, dtype=np.int64))
        global_idx_parts.append(local_idx + global_cursor)
        task_idx_parts.append(np.full(ep_len, task_idx, dtype=np.int64))
        s12_parts.append(s12)
        s36_parts.append(s36)
        a12_parts.append(a12)
        ad12_parts.append(ad12)

        ep_row: dict[str, Any] = {
            "episode_index": ep_pos,
            "tasks": [ep_task],
            "length": ep_len,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": global_cursor,
            "dataset_to_index": global_cursor + ep_len,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        src_paths = ep.get("video_paths") if isinstance(ep.get("video_paths"), Mapping) else None
        for cam in cam_keys:
            vk = f"observation.images.{cam}"
            vid_dir = root / "videos" / vk / "chunk-000"
            vid_dir.mkdir(parents=True, exist_ok=True)
            dst_mp4 = vid_dir / f"file-{ep_pos:03d}.mp4"
            if src_paths and cam in src_paths:
                src_mp4 = Path(src_paths[cam]).resolve()
                if src_mp4 != dst_mp4.resolve():
                    shutil.copy2(src_mp4, dst_mp4)
            if not dst_mp4.is_file() or dst_mp4.stat().st_size == 0:
                raise FileNotFoundError(f"Missing pre-streamed MP4 for ep={ep_pos} cam={cam}: {dst_mp4}")
            ep_row[f"videos/{vk}/chunk_index"] = 0
            ep_row[f"videos/{vk}/file_index"] = ep_pos
            ep_row[f"videos/{vk}/from_timestamp"] = 0.0
            ep_row[f"videos/{vk}/to_timestamp"] = float(ep_len) / float(fps)

        ep_rows.append(ep_row)
        global_cursor += ep_len

    s12_all = np.concatenate(s12_parts, axis=0)
    s36_all = np.concatenate(s36_parts, axis=0)
    a12_all = np.concatenate(a12_parts, axis=0)
    ad12_all = np.concatenate(ad12_parts, axis=0)

    def _fsl(mat: np.ndarray, width: int) -> pa.FixedSizeListArray:
        return pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1), type=pa.float32()), width)

    data_table = pa.table(
        {
            "timestamp": pa.array(np.concatenate(ts_parts, axis=0), type=pa.float32()),
            "frame_index": pa.array(np.concatenate(frame_idx_parts, axis=0), type=pa.int64()),
            "episode_index": pa.array(np.concatenate(ep_idx_parts, axis=0), type=pa.int64()),
            "index": pa.array(np.concatenate(global_idx_parts, axis=0), type=pa.int64()),
            "task_index": pa.array(np.concatenate(task_idx_parts, axis=0), type=pa.int64()),
            "observation.state": _fsl(s12_all, CANONICAL_ACTION_WIDTH),
            "observation.state_deployable_36d": _fsl(s36_all, CANONICAL_DEPLOYABLE_STATE_WIDTH),
            "action": _fsl(a12_all, CANONICAL_ACTION_WIDTH),
            "action.delta_norm_12": _fsl(ad12_all, CANONICAL_ACTION_WIDTH),
        }
    )
    pq.write_table(data_table, data_dir / "file-000.parquet")

    ep_data: dict[str, pa.Array] = {
        "episode_index": pa.array([r["episode_index"] for r in ep_rows], type=pa.int64()),
        "tasks": pa.array([r["tasks"] for r in ep_rows], type=pa.list_(pa.string())),
        "length": pa.array([r["length"] for r in ep_rows], type=pa.int64()),
        "data/chunk_index": pa.array([r["data/chunk_index"] for r in ep_rows], type=pa.int64()),
        "data/file_index": pa.array([r["data/file_index"] for r in ep_rows], type=pa.int64()),
        "dataset_from_index": pa.array([r["dataset_from_index"] for r in ep_rows], type=pa.int64()),
        "dataset_to_index": pa.array([r["dataset_to_index"] for r in ep_rows], type=pa.int64()),
        "meta/episodes/chunk_index": pa.array([r["meta/episodes/chunk_index"] for r in ep_rows], type=pa.int64()),
        "meta/episodes/file_index": pa.array([r["meta/episodes/file_index"] for r in ep_rows], type=pa.int64()),
    }
    for cam in cam_keys:
        vk = f"observation.images.{cam}"
        ep_data[f"videos/{vk}/chunk_index"] = pa.array(
            [r[f"videos/{vk}/chunk_index"] for r in ep_rows], type=pa.int64()
        )
        ep_data[f"videos/{vk}/file_index"] = pa.array([r[f"videos/{vk}/file_index"] for r in ep_rows], type=pa.int64())
        ep_data[f"videos/{vk}/from_timestamp"] = pa.array(
            [r[f"videos/{vk}/from_timestamp"] for r in ep_rows], type=pa.float64()
        )
        ep_data[f"videos/{vk}/to_timestamp"] = pa.array(
            [r[f"videos/{vk}/to_timestamp"] for r in ep_rows], type=pa.float64()
        )
    pq.write_table(pa.table(ep_data), ep_meta_dir / "file-000.parquet")

    j_names = list(joint_order)
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [CANONICAL_ACTION_WIDTH], "names": j_names},
        "observation.state_deployable_36d": {
            "dtype": "float32",
            "shape": [CANONICAL_DEPLOYABLE_STATE_WIDTH],
            "names": [f"proprio_{i}" for i in range(CANONICAL_DEPLOYABLE_STATE_WIDTH)],
        },
        "action": {"dtype": "float32", "shape": [CANONICAL_ACTION_WIDTH], "names": j_names},
        "action.delta_norm_12": {"dtype": "float32", "shape": [CANONICAL_ACTION_WIDTH], "names": j_names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cam in cam_keys:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": [h, w, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": h,
                "video.width": w,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.fps": int(fps),
                "video.channels": 3,
                "has_audio": False,
                "is_depth_map": False,
            },
        }
    info_json = {
        "codebase_version": "v3.0",
        "robot_type": "so101_bimanual",
        "category": str(category_tag),
        "total_episodes": len(episodes),
        "total_frames": global_cursor,
        "total_tasks": len(tasks_seen),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": int(fps),
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "video_backends": sorted(set(str(b) for b in video_backends)),
        "features": features,
    }
    _atomic_write_json(meta_dir / "info.json", info_json)

    stats_json: dict[str, Any] = {
        "observation.state": _compute_vec_stats(s12_all),
        "observation.state_deployable_36d": _compute_vec_stats(s36_all),
        "action": _compute_vec_stats(a12_all),
        "action.delta_norm_12": _compute_vec_stats(ad12_all),
    }
    for cam in cam_keys:
        stats_json[f"observation.images.{cam}"] = _compute_rgb_stats(rgb_samples_per_cam[cam])
    _atomic_write_json(meta_dir / "stats.json", stats_json)

    summary = {
        "category": str(category_tag),
        "output_dir": str(root),
        "codebase_version": "v3.0",
        "fps": int(fps),
        "total_episodes": len(episodes),
        "total_frames": global_cursor,
        "total_tasks": len(tasks_seen),
        "camera_keys": list(cam_keys),
        "video_backends": sorted(set(str(b) for b in video_backends)),
        "tasks_parquet_present": (meta_dir / "tasks.parquet").is_file(),
        "tasks_jsonl_present": legacy_tasks.exists(),
    }
    _atomic_write_json(root / "export_summary.json", summary)
    return summary


__all__ = [
    "CANONICAL_ACTION_WIDTH",
    "CANONICAL_CATEGORIES",
    "CANONICAL_DEPLOYABLE_STATE_WIDTH",
    "CANONICAL_FPS",
    "CANONICAL_JOINT_ORDER",
    "DEFAULT_CAMERA_KEYS",
    "DEFAULT_TASK_PROMPT",
    "PROJECT1_CAMERA_KEYS",
    "CategoryDatasetExporter",
    "StreamingMP4Writer",
    "export_lerobot_v3_category",
    "export_lerobot_v3_four_categories",
    "find_video_backend",
    "validate_lerobot_v3_layout",
    "verify_mp4_container",
    "write_unified_lerobot_v3_from_streamed_episodes",
]
