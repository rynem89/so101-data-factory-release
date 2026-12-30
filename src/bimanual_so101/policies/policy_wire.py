"""Standalone PolicyWire v1 TCP client/server for ACT and Diffusion policies.

Supports:
- Protocol v1 typed UTF-8 JSON header + raw contiguous NumPy payload framing
  over ``127.0.0.1`` TCP (zero arbitrary object serialization).
- Calibrated 3-camera layout (``overview``, ``left_wrist``, ``right_wrist``).
- Optional deterministic DDIM latent ``noise`` tensor for reproducible Diffusion eval.
- Both single-env (``STEP_OBS``) and batched-wave (``STEP_OBS_BATCH``) inference.
"""

from __future__ import annotations

import contextlib
import http.client
import inspect
import json
import socket
import struct
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import numpy as np

PROTOCOL_VERSION = 1
CAMERA_NAMES: tuple[str, ...] = ("overview", "left_wrist", "right_wrist")
CAMERA_NAMES_4CAM: tuple[str, ...] = ("overview_ego", "overview_exo", "left_wrist", "right_wrist")
SUPPORTED_CAMERA_SETS: tuple[tuple[str, ...], ...] = (
    CAMERA_NAMES,
    CAMERA_NAMES_4CAM,
    ("overview", "overview_exo", "left_wrist", "right_wrist"),
    ("overview_ego", "overview", "left_wrist", "right_wrist"),
)
ACTION_WIDTH = 12
STATE_DEPLOYABLE_WIDTH = 36
DEFAULT_IMAGE_HEIGHT = 480
DEFAULT_IMAGE_WIDTH = 480

BIMANUAL_JOINT_ORDER: tuple[str, ...] = (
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

VALID_ACTION_REPRESENTATIONS: tuple[str, ...] = (
    "absolute_q_target",
    "chunk_start_relative_arm_abs_jaw",
)
VALID_RELATIVE_ANCHORS: tuple[str, ...] = (
    "none",
    "chunk_start_q_measured",
)
VALID_POLICY_KINDS: tuple[str, ...] = (
    "act",
    "diffusion",
    "mock",
)

MAX_HEADER_BYTES = 65_536
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_BATCH_PAYLOAD_BYTES = 128 * 1024 * 1024
_HEADER_LEN_STRUCT = struct.Struct("!I")


class PolicyWireError(RuntimeError):
    """Base error for typed policy wire protocol failures."""


class PolicyWireTimeoutError(PolicyWireError):
    """Raised when a socket read or write times out."""


class PolicyWireProtocolError(PolicyWireError):
    """Raised on framing, schema, validation, or server-reported protocol errors."""


class PolicyInferenceBackend(Protocol):
    """Backend interface implemented by policy servers and ``MockPolicyWireBackend``."""

    def hello_metadata(self) -> dict[str, Any]:
        """Return negotiated server capabilities and model metadata."""

    def reset(self, *, episode_id: int, reset_epoch: int, task_prompt: str) -> dict[str, Any]:
        """Reset per-episode server state."""

    def infer_chunk(
        self,
        *,
        episode_id: int,
        reset_epoch: int,
        control_tick: int,
        generation_id: int,
        q_measured_12: np.ndarray,
        obs_deployable_36d: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str | None,
        noise: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Predict an action chunk of shape ``(H, 12)`` float32 and metadata dict."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_finite_float_array(arr: Any, *, name: str) -> np.ndarray:
    if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        arr = arr.detach().cpu().numpy()
    np_arr = np.asarray(arr)
    if np_arr.dtype.kind not in ("f", "i", "u", "b"):
        raise PolicyWireProtocolError(f"{name} must be numeric, got dtype={np_arr.dtype}")
    arr_f32 = np.ascontiguousarray(np_arr, dtype=np.float32)
    if not np.isfinite(arr_f32).all():
        raise PolicyWireProtocolError(f"{name} contains NaN or Inf")
    return arr_f32


def _to_uint8_numpy(img: Any) -> np.ndarray:
    if hasattr(img, "detach") and hasattr(img, "cpu") and hasattr(img, "numpy"):
        img = img.detach().cpu().numpy()
    return np.asarray(img)


def resolve_camera_names(images: Mapping[str, Any], declared: Sequence[str] | None = None) -> tuple[str, ...]:
    """Validate and return canonical ordered camera keys (3-cam or 4-cam)."""
    if not isinstance(images, Mapping):
        raise PolicyWireProtocolError(f"images must be a dict/mapping, got {type(images).__name__}")
    keys = set(images.keys())
    if declared is not None:
        decl_tuple = tuple(str(c) for c in declared)
        if decl_tuple not in SUPPORTED_CAMERA_SETS:
            raise PolicyWireProtocolError(
                f"Unsupported camera_names={decl_tuple}; expected one of {SUPPORTED_CAMERA_SETS}"
            )
        if keys != set(decl_tuple):
            missing = [c for c in decl_tuple if c not in keys]
            extra = [c for c in keys if c not in decl_tuple]
            raise PolicyWireProtocolError(
                f"images keys mismatch declared {decl_tuple}; missing={missing}, extra={extra}"
            )
        return decl_tuple
    for candidate in SUPPORTED_CAMERA_SETS:
        if keys == set(candidate):
            return candidate
    raise PolicyWireProtocolError(
        f"images keys {sorted(keys)} do not match any supported 3/4-camera layout: {SUPPORTED_CAMERA_SETS}"
    )


def validate_step_obs_inputs(
    q_measured_12: np.ndarray,
    obs_deployable_36d: np.ndarray,
    images: Mapping[str, np.ndarray],
    *,
    expected_height: int | None = None,
    expected_width: int | None = None,
    camera_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Validate and normalize ``STEP_OBS`` inputs (3 or 4 RGB uint8 cameras)."""
    q_arr = _validate_finite_float_array(q_measured_12, name="q_measured_12")
    if q_arr.shape != (ACTION_WIDTH,):
        raise PolicyWireProtocolError(f"q_measured_12 must have shape ({ACTION_WIDTH},), got {q_arr.shape}")

    obs_arr = _validate_finite_float_array(obs_deployable_36d, name="obs_deployable_36d")
    if obs_arr.shape != (STATE_DEPLOYABLE_WIDTH,):
        raise PolicyWireProtocolError(
            f"obs_deployable_36d must have shape ({STATE_DEPLOYABLE_WIDTH},), got {obs_arr.shape}"
        )

    ordered_cams = resolve_camera_names(images, declared=camera_names)
    clean_images: dict[str, np.ndarray] = {}
    ref_shape: tuple[int, int, int] | None = None
    for cam in ordered_cams:
        img = _to_uint8_numpy(images[cam])
        if img.dtype != np.uint8:
            raise PolicyWireProtocolError(f"images[{cam!r}] must have dtype uint8, got {img.dtype}")
        if img.ndim != 3 or img.shape[2] != 3:
            raise PolicyWireProtocolError(f"images[{cam!r}] must have shape (H, W, 3), got {img.shape}")
        h, w, _ = img.shape
        if h <= 0 or w <= 0:
            raise PolicyWireProtocolError(f"images[{cam!r}] has empty spatial shape {img.shape}")
        if expected_height is not None and h != int(expected_height):
            raise PolicyWireProtocolError(f"images[{cam!r}] height must be {expected_height}, got {h}")
        if expected_width is not None and w != int(expected_width):
            raise PolicyWireProtocolError(f"images[{cam!r}] width must be {expected_width}, got {w}")
        if ref_shape is None:
            ref_shape = (int(h), int(w), 3)
        elif img.shape != ref_shape:
            raise PolicyWireProtocolError(f"images[{cam!r}] shape {img.shape} mismatches {ref_shape}")
        clean_images[cam] = np.ascontiguousarray(img, dtype=np.uint8)

    return q_arr, obs_arr, clean_images


def validate_action_chunk(chunk: np.ndarray, *, action_width: int = ACTION_WIDTH) -> np.ndarray:
    """Validate an action chunk of shape ``(H>=1, action_width)`` float32 and finite."""
    arr = _validate_finite_float_array(chunk, name="action_chunk")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != int(action_width):
        raise PolicyWireProtocolError(f"action_chunk must have shape (H>=1, {action_width}), got {arr.shape}")
    return arr


def encode_message(
    header: dict[str, Any],
    tensors: dict[str, np.ndarray] | None = None,
    *,
    max_payload_bytes: int | None = None,
) -> tuple[bytes, list[memoryview]]:
    """Serialize a typed JSON header and contiguous raw tensor views."""
    header_out = dict(header)
    header_out["protocol_version"] = PROTOCOL_VERSION
    payload_limit = (
        int(max_payload_bytes)
        if max_payload_bytes is not None
        else (MAX_BATCH_PAYLOAD_BYTES if header_out.get("cmd") in ("STEP_OBS_BATCH", "OK_BATCH") else MAX_PAYLOAD_BYTES)
    )
    tensor_specs: list[dict[str, Any]] = []
    payload_views: list[memoryview] = []
    offset = 0

    for name, arr in (tensors or {}).items():
        c_arr = np.ascontiguousarray(arr)
        if c_arr.dtype.kind == "f" and not np.isfinite(c_arr).all():
            raise PolicyWireProtocolError(f"Outgoing tensor {name!r} contains NaN or Inf")
        raw_view = memoryview(c_arr).cast("B")
        nbytes = int(raw_view.nbytes)
        if offset + nbytes > payload_limit:
            raise PolicyWireProtocolError(f"Payload exceeds MAX_PAYLOAD_BYTES ({offset + nbytes} > {payload_limit})")
        tensor_specs.append(
            {
                "name": str(name),
                "dtype": c_arr.dtype.str,
                "shape": [int(dim) for dim in c_arr.shape],
                "nbytes": nbytes,
                "offset": offset,
            }
        )
        payload_views.append(raw_view)
        offset += nbytes

    header_out["tensors"] = tensor_specs
    header_out["payload_bytes"] = offset
    header_bytes = json.dumps(header_out, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(header_bytes) == 0 or len(header_bytes) > MAX_HEADER_BYTES:
        raise PolicyWireProtocolError(f"Header size {len(header_bytes)} out of bounds (1..{MAX_HEADER_BYTES})")
    frame_prefix = _HEADER_LEN_STRUCT.pack(len(header_bytes)) + header_bytes
    return frame_prefix, payload_views


def send_frame(
    sock: socket.socket,
    header: dict[str, Any],
    tensors: dict[str, np.ndarray] | None = None,
    *,
    max_payload_bytes: int | None = None,
) -> None:
    """Send one length-prefixed JSON + contiguous tensor frame over ``sock``."""
    try:
        frame_prefix, payload_views = encode_message(header, tensors, max_payload_bytes=max_payload_bytes)
        sock.sendall(frame_prefix)
        for mv in payload_views:
            sock.sendall(mv)
    except TimeoutError as exc:
        raise PolicyWireTimeoutError(f"Socket send timed out: {exc}") from exc
    except OSError as exc:
        raise PolicyWireProtocolError(f"Socket send failed: {exc}") from exc


def _recv_exact(sock: socket.socket, nbytes: int) -> bytearray:
    if nbytes == 0:
        return bytearray()
    buf = bytearray(nbytes)
    view = memoryview(buf)
    received = 0
    while received < nbytes:
        try:
            chunk_len = sock.recv_into(view[received:])
        except TimeoutError as exc:
            raise PolicyWireTimeoutError(f"Socket recv timed out after {received}/{nbytes} bytes") from exc
        except OSError as exc:
            raise PolicyWireProtocolError(f"Socket recv failed: {exc}") from exc
        if chunk_len == 0:
            raise PolicyWireProtocolError(f"Unexpected EOF after {received}/{nbytes} bytes")
        received += chunk_len
    return buf


def recv_frame(sock: socket.socket) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Receive and validate one length-prefixed JSON + raw tensor frame."""
    len_buf = _recv_exact(sock, _HEADER_LEN_STRUCT.size)
    (header_len,) = _HEADER_LEN_STRUCT.unpack(len_buf)
    if header_len <= 0 or header_len > MAX_HEADER_BYTES:
        raise PolicyWireProtocolError(f"Invalid header_len={header_len} (allowed 1..{MAX_HEADER_BYTES})")

    header_raw = bytes(_recv_exact(sock, header_len))
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PolicyWireProtocolError(f"Invalid JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise PolicyWireProtocolError("Frame header must be a JSON object")
    if header.get("protocol_version") != PROTOCOL_VERSION:
        raise PolicyWireProtocolError(
            f"Protocol version mismatch: expected {PROTOCOL_VERSION}, got {header.get('protocol_version')}"
        )

    payload_bytes = header.get("payload_bytes", 0)
    payload_limit = (
        MAX_BATCH_PAYLOAD_BYTES if header.get("cmd") in ("STEP_OBS_BATCH", "OK_BATCH") else MAX_PAYLOAD_BYTES
    )
    if not _is_strict_int(payload_bytes) or payload_bytes < 0 or payload_bytes > payload_limit:
        raise PolicyWireProtocolError(f"Invalid payload_bytes={payload_bytes!r} (allowed 0..{payload_limit})")

    tensor_specs = header.get("tensors", [])
    if not isinstance(tensor_specs, list):
        raise PolicyWireProtocolError("Header 'tensors' field must be a list")

    payload_buf = _recv_exact(sock, payload_bytes)
    payload_mv = memoryview(payload_buf)

    tensors: dict[str, np.ndarray] = {}
    cursor = 0
    for spec in tensor_specs:
        if not isinstance(spec, dict):
            raise PolicyWireProtocolError("Tensor spec entry must be a dict")
        name = spec.get("name")
        dtype_str = spec.get("dtype")
        shape_raw = spec.get("shape")
        nbytes = spec.get("nbytes")
        offset = spec.get("offset")
        if not isinstance(name, str) or not name:
            raise PolicyWireProtocolError(f"Invalid tensor name: {name!r}")
        if name in tensors:
            raise PolicyWireProtocolError(f"Duplicate tensor name: {name!r}")
        if not isinstance(dtype_str, str):
            raise PolicyWireProtocolError(f"Invalid dtype for {name!r}: {dtype_str!r}")
        try:
            dtype = np.dtype(dtype_str)
        except TypeError as exc:
            raise PolicyWireProtocolError(f"Unsupported dtype {dtype_str!r} for {name!r}") from exc
        if dtype.hasobject or dtype.kind not in ("f", "i", "u", "b"):
            raise PolicyWireProtocolError(f"Disallowed dtype {dtype} for {name!r}")
        if not isinstance(shape_raw, list) or any(not _is_strict_int(d) or d < 0 for d in shape_raw):
            raise PolicyWireProtocolError(f"Invalid shape for {name!r}: {shape_raw!r}")
        shape = tuple(int(d) for d in shape_raw)
        expected_elems = 1
        for dim in shape:
            expected_elems *= dim
        expected_nbytes = expected_elems * int(dtype.itemsize)
        if not _is_strict_int(nbytes) or nbytes != expected_nbytes:
            raise PolicyWireProtocolError(f"nbytes mismatch for {name!r}: expected {expected_nbytes}, got {nbytes!r}")
        if not _is_strict_int(offset) or offset != cursor or offset + nbytes > payload_bytes:
            raise PolicyWireProtocolError(
                f"Tensor offset mismatch for {name!r}: offset={offset!r}, expected={cursor}, payload={payload_bytes}"
            )
        arr = np.frombuffer(payload_mv[offset : offset + nbytes], dtype=dtype).reshape(shape).copy()
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise PolicyWireProtocolError(f"Incoming tensor {name!r} contains NaN or Inf")
        tensors[name] = arr
        cursor += nbytes

    if cursor != payload_bytes:
        raise PolicyWireProtocolError(f"Payload byte count mismatch: unpacked {cursor} bytes, declared {payload_bytes}")
    return header, tensors


def _validate_hello_response(header: dict[str, Any]) -> dict[str, Any]:
    required_keys = (
        "policy_type",
        "policy_path",
        "prediction_horizon",
        "execution_horizon",
        "action_width",
        "action_representation",
        "relative_action_anchor",
        "dtype",
        "server_vram_mib",
    )
    missing = [k for k in required_keys if k not in header]
    if missing:
        raise PolicyWireProtocolError(f"HELLO response missing required keys: {missing}")
    if int(header["action_width"]) != ACTION_WIDTH:
        raise PolicyWireProtocolError(f"Server action_width must be {ACTION_WIDTH}, got {header['action_width']}")
    if int(header["prediction_horizon"]) < 1 or int(header["execution_horizon"]) < 1:
        raise PolicyWireProtocolError("prediction_horizon and execution_horizon must be >= 1")
    if header["action_representation"] not in VALID_ACTION_REPRESENTATIONS:
        raise PolicyWireProtocolError(f"Unsupported action_representation={header['action_representation']!r}")
    if header["relative_action_anchor"] not in VALID_RELATIVE_ANCHORS:
        raise PolicyWireProtocolError(f"Unsupported relative_action_anchor={header['relative_action_anchor']!r}")
    result: dict[str, Any] = {
        "policy_type": str(header["policy_type"]),
        "policy_path": str(header["policy_path"]),
        "prediction_horizon": int(header["prediction_horizon"]),
        "execution_horizon": int(header["execution_horizon"]),
        "action_width": int(header["action_width"]),
        "action_representation": str(header["action_representation"]),
        "relative_action_anchor": str(header["relative_action_anchor"]),
        "dtype": str(header["dtype"]),
        "server_vram_mib": header["server_vram_mib"],
    }
    for bool_key in ("supports_noise", "supports_batch"):
        if bool_key in header:
            if not isinstance(header[bool_key], bool):
                raise PolicyWireProtocolError(f"HELLO {bool_key} must be bool, got {type(header[bool_key]).__name__}")
            result[bool_key] = bool(header[bool_key])
    if "noise_shape" in header and header["noise_shape"] is not None:
        raw_ns = header["noise_shape"]
        if not isinstance(raw_ns, list) or not raw_ns or any(not _is_strict_int(d) or d < 1 for d in raw_ns):
            raise PolicyWireProtocolError(f"HELLO noise_shape must be list[int >= 1], got {raw_ns!r}")
        result["noise_shape"] = [int(d) for d in raw_ns]
    if "supported_cameras" in header and header["supported_cameras"] is not None:
        result["supported_cameras"] = [str(c) for c in header["supported_cameras"]]
    return result


class PolicyWireClient:
    """Synchronous Protocol v1 TCP client supporting 3-cam, 4-cam, batching, and LoRN noise."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5557, timeout_s: float = 30.0) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None

    def __enter__(self) -> PolicyWireClient:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> None:
        if self._sock is not None:
            return
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            sock.settimeout(self.timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = sock
        except TimeoutError as exc:
            raise PolicyWireTimeoutError(f"Timed out connecting to {self.host}:{self.port}") from exc
        except OSError as exc:
            raise PolicyWireProtocolError(f"Failed to connect to {self.host}:{self.port}: {exc}") from exc

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _request(
        self,
        header: dict[str, Any],
        tensors: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        send_frame(self._sock, header, tensors)
        resp_header, resp_tensors = recv_frame(self._sock)
        cmd = resp_header.get("cmd")
        if cmd == "ERROR":
            code = resp_header.get("error_code", "server_error")
            msg = resp_header.get("message", "unknown error")
            raise PolicyWireProtocolError(f"Policy server error [{code}]: {msg}")
        if cmd != "OK":
            raise PolicyWireProtocolError(f"Expected cmd='OK' or 'ERROR', got {cmd!r}")
        return resp_header, resp_tensors

    def hello(self) -> dict[str, Any]:
        resp_header, _ = self._request({"cmd": "HELLO"})
        return _validate_hello_response(resp_header)

    def reset(self, *, episode_id: int, reset_epoch: int, task_prompt: str) -> dict[str, Any]:
        resp_header, _ = self._request(
            {
                "cmd": "RESET",
                "episode_id": int(episode_id),
                "reset_epoch": int(reset_epoch),
                "task_prompt": str(task_prompt),
            }
        )
        if resp_header.get("episode_id") != int(episode_id) or resp_header.get("reset_epoch") != int(reset_epoch):
            raise PolicyWireProtocolError(
                f"RESET echo mismatch: sent ({episode_id}, {reset_epoch}), "
                f"got ({resp_header.get('episode_id')}, {resp_header.get('reset_epoch')})"
            )
        return {
            "episode_id": int(resp_header["episode_id"]),
            "reset_epoch": int(resp_header["reset_epoch"]),
            "status": str(resp_header.get("status", "ready")),
        }

    def step_obs(
        self,
        *,
        episode_id: int,
        reset_epoch: int,
        control_tick: int,
        generation_id: int,
        q_measured_12: np.ndarray,
        obs_deployable_36d: np.ndarray,
        images: Mapping[str, np.ndarray],
        task_prompt: str | None = None,
        expected_height: int | None = None,
        expected_width: int | None = None,
        noise: np.ndarray | Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        q_arr, obs_arr, clean_images = validate_step_obs_inputs(
            q_measured_12,
            obs_deployable_36d,
            images,
            expected_height=expected_height,
            expected_width=expected_width,
        )
        cam_names = tuple(clean_images.keys())
        req_header: dict[str, Any] = {
            "cmd": "STEP_OBS",
            "episode_id": int(episode_id),
            "reset_epoch": int(reset_epoch),
            "control_tick": int(control_tick),
            "generation_id": int(generation_id),
        }
        # Omit camera_names on standard 3-cam layout for byte-parity with Project 1 v1 server.
        if cam_names != CAMERA_NAMES:
            req_header["camera_names"] = list(cam_names)
        if task_prompt is not None:
            req_header["task_prompt"] = str(task_prompt)

        tensors: dict[str, np.ndarray] = {
            "q_measured_12": q_arr,
            "obs_deployable_36d": obs_arr,
        }
        for cam in cam_names:
            tensors[f"image_{cam}"] = clean_images[cam]

        if noise is not None:
            arr = _validate_finite_float_array(noise, name="noise")
            if arr.ndim == 2:
                arr = arr.reshape((1, arr.shape[0], arr.shape[1]))
            if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 1:
                raise ValueError(f"noise must have shape (B>=1, C>=1, D>=1) or (C>=1, D>=1), got {arr.shape}")
            req_header["has_noise"] = True
            tensors["noise"] = arr

        resp_header, resp_tensors = self._request(req_header, tensors)
        for field_name, expected_val in (
            ("episode_id", int(episode_id)),
            ("reset_epoch", int(reset_epoch)),
            ("control_tick", int(control_tick)),
            ("generation_id", int(generation_id)),
        ):
            if resp_header.get(field_name) != expected_val:
                raise PolicyWireProtocolError(
                    f"STEP_OBS {field_name} mismatch: expected {expected_val}, got {resp_header.get(field_name)!r}"
                )
        if "action_chunk" not in resp_tensors:
            raise PolicyWireProtocolError("STEP_OBS response missing 'action_chunk' tensor")
        chunk = validate_action_chunk(resp_tensors["action_chunk"], action_width=ACTION_WIDTH)
        action_rep = str(resp_header.get("action_representation", ""))
        if action_rep not in VALID_ACTION_REPRESENTATIONS:
            raise PolicyWireProtocolError(f"Invalid response action_representation={action_rep!r}")
        rel_anchor = str(resp_header.get("relative_action_anchor", "none"))
        if rel_anchor not in VALID_RELATIVE_ANCHORS:
            raise PolicyWireProtocolError(f"Invalid response relative_action_anchor={rel_anchor!r}")
        infer_ms = resp_header.get("infer_ms")
        if not isinstance(infer_ms, (int, float)) or not np.isfinite(float(infer_ms)):
            raise PolicyWireProtocolError(f"Invalid infer_ms in response: {infer_ms!r}")
        return {
            "episode_id": int(resp_header["episode_id"]),
            "reset_epoch": int(resp_header["reset_epoch"]),
            "control_tick": int(resp_header["control_tick"]),
            "generation_id": int(resp_header["generation_id"]),
            "action_chunk": chunk,
            "action_representation": action_rep,
            "relative_action_anchor": rel_anchor,
            "infer_ms": float(infer_ms),
            "server_vram_mib": resp_header.get("server_vram_mib"),
        }

    def reset_batch(
        self,
        *,
        episode_ids: Sequence[int] | np.ndarray,
        reset_epochs: Sequence[int] | np.ndarray,
        task_prompt: str,
    ) -> dict[str, Any]:
        ep_list = [int(x) for x in episode_ids]
        epoch_list = [int(x) for x in reset_epochs]
        if not ep_list or len(ep_list) != len(epoch_list):
            raise PolicyWireProtocolError("reset_batch requires non-empty matching episode_ids and reset_epochs")
        resp_header, _ = self._request(
            {
                "cmd": "RESET_BATCH",
                "batch_size": len(ep_list),
                "episode_ids": ep_list,
                "reset_epochs": epoch_list,
                "task_prompt": str(task_prompt),
            }
        )
        return {
            "batch_size": int(resp_header.get("batch_size", len(ep_list))),
            "status": str(resp_header.get("status", "ready")),
        }

    def step_obs_batch(
        self,
        *,
        episode_ids: Sequence[int] | np.ndarray,
        reset_epochs: Sequence[int] | np.ndarray,
        control_ticks: Sequence[int] | np.ndarray,
        generation_id: int,
        q_measured_12: np.ndarray,
        obs_deployable_36d: np.ndarray,
        images: Mapping[str, np.ndarray],
        task_prompt: str | None = None,
        expected_height: int | None = None,
        expected_width: int | None = None,
        noise: np.ndarray | None = None,
    ) -> dict[str, Any]:
        ep_list = [int(x) for x in episode_ids]
        epoch_list = [int(x) for x in reset_epochs]
        tick_list = [int(x) for x in control_ticks]
        b = len(ep_list)
        if b < 1 or len(epoch_list) != b or len(tick_list) != b:
            raise PolicyWireProtocolError(
                "step_obs_batch requires non-empty matching episode_ids, reset_epochs, control_ticks"
            )

        q_arr = _validate_finite_float_array(q_measured_12, name="q_measured_12")
        if q_arr.ndim == 2 and q_arr.shape != (b, ACTION_WIDTH):
            raise PolicyWireProtocolError(
                f"q_measured_12 shape must be ({b}, {ACTION_WIDTH}) or ({b}, T, {ACTION_WIDTH}), got {q_arr.shape}"
            )
        if q_arr.ndim == 3 and (q_arr.shape[0] != b or q_arr.shape[1] < 1 or q_arr.shape[2] != ACTION_WIDTH):
            raise PolicyWireProtocolError(f"q_measured_12 shape must be ({b}, T>=1, {ACTION_WIDTH}), got {q_arr.shape}")
        if q_arr.ndim not in (2, 3):
            raise PolicyWireProtocolError(f"q_measured_12 must be 2D or 3D, got {q_arr.shape}")

        obs_arr = _validate_finite_float_array(obs_deployable_36d, name="obs_deployable_36d")
        if obs_arr.ndim == 2 and obs_arr.shape != (b, STATE_DEPLOYABLE_WIDTH):
            raise PolicyWireProtocolError(
                f"obs_deployable_36d shape must be ({b}, {STATE_DEPLOYABLE_WIDTH}), got {obs_arr.shape}"
            )
        if obs_arr.ndim == 3 and (
            obs_arr.shape[0] != b or obs_arr.shape[1] < 1 or obs_arr.shape[2] != STATE_DEPLOYABLE_WIDTH
        ):
            raise PolicyWireProtocolError(
                f"obs_deployable_36d shape must be ({b}, T>=1, {STATE_DEPLOYABLE_WIDTH}), got {obs_arr.shape}"
            )
        if obs_arr.ndim not in (2, 3):
            raise PolicyWireProtocolError(f"obs_deployable_36d must be 2D or 3D, got {obs_arr.shape}")

        cam_names = resolve_camera_names(images)
        req_header: dict[str, Any] = {
            "cmd": "STEP_OBS_BATCH",
            "batch_size": b,
            "episode_ids": ep_list,
            "reset_epochs": epoch_list,
            "control_ticks": tick_list,
            "generation_id": int(generation_id),
        }
        if cam_names != CAMERA_NAMES:
            req_header["camera_names"] = list(cam_names)
        if task_prompt is not None:
            req_header["task_prompt"] = str(task_prompt)

        tensors: dict[str, np.ndarray] = {
            "q_measured_12": q_arr,
            "obs_deployable_36d": obs_arr,
        }
        for cam in cam_names:
            img = _to_uint8_numpy(images[cam])
            if img.dtype != np.uint8:
                raise PolicyWireProtocolError(f"images[{cam!r}] must be uint8, got {img.dtype}")
            if img.ndim == 4:
                if img.shape[0] != b or img.shape[3] != 3:
                    raise PolicyWireProtocolError(f"images[{cam!r}] shape must be ({b}, H, W, 3), got {img.shape}")
                ih, iw = int(img.shape[1]), int(img.shape[2])
            elif img.ndim == 5:
                if img.shape[0] != b or img.shape[1] < 1 or img.shape[4] != 3:
                    raise PolicyWireProtocolError(
                        f"images[{cam!r}] shape must be ({b}, T>=1, H, W, 3), got {img.shape}"
                    )
                ih, iw = int(img.shape[2]), int(img.shape[3])
            else:
                raise PolicyWireProtocolError(f"images[{cam!r}] must be 4D or 5D, got {img.shape}")
            if expected_height is not None and ih != int(expected_height):
                raise PolicyWireProtocolError(f"images[{cam!r}] height must be {expected_height}, got {ih}")
            if expected_width is not None and iw != int(expected_width):
                raise PolicyWireProtocolError(f"images[{cam!r}] width must be {expected_width}, got {iw}")
            tensors[f"image_{cam}"] = np.ascontiguousarray(img, dtype=np.uint8)

        if noise is not None:
            noise_arr = _validate_finite_float_array(noise, name="noise")
            if noise_arr.ndim != 3 or noise_arr.shape[0] != b or noise_arr.shape[1] < 1 or noise_arr.shape[2] < 1:
                raise PolicyWireProtocolError(
                    f"step_obs_batch noise shape must be ({b}, H>=1, D>=1), got {noise_arr.shape}"
                )
            req_header["has_noise"] = True
            tensors["noise"] = noise_arr

        resp_header, resp_tensors = self._request(req_header, tensors)
        if resp_header.get("generation_id") != int(generation_id):
            got_gen = resp_header.get("generation_id")
            raise PolicyWireProtocolError(
                f"STEP_OBS_BATCH generation_id mismatch: expected {generation_id}, got {got_gen!r}"
            )
        if "action_chunks" not in resp_tensors:
            raise PolicyWireProtocolError("STEP_OBS_BATCH response missing 'action_chunks' tensor")
        chunks = _validate_finite_float_array(resp_tensors["action_chunks"], name="action_chunks")
        if chunks.ndim != 3 or chunks.shape[0] != b or chunks.shape[1] < 1 or chunks.shape[2] != ACTION_WIDTH:
            raise PolicyWireProtocolError(
                f"action_chunks must have shape ({b}, H>=1, {ACTION_WIDTH}), got {chunks.shape}"
            )
        infer_ms = resp_header.get("infer_ms")
        if not isinstance(infer_ms, (int, float)) or not np.isfinite(float(infer_ms)):
            raise PolicyWireProtocolError(f"Invalid infer_ms in batch response: {infer_ms!r}")
        return {
            "generation_id": int(resp_header["generation_id"]),
            "action_chunks": chunks,
            "action_representation": str(resp_header.get("action_representation", "absolute_q_target")),
            "relative_action_anchor": str(resp_header.get("relative_action_anchor", "none")),
            "infer_ms": float(infer_ms),
            "server_vram_mib": resp_header.get("server_vram_mib"),
        }


@dataclass
class _SessionState:
    active_episode_id: int | None = None
    active_reset_epoch: int | None = None
    last_generation_id: int = -1


class PolicyWireServer:
    """Single-process sequential TCP server wrapping a ``PolicyInferenceBackend``."""

    def __init__(
        self,
        backend: PolicyInferenceBackend,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        expected_height: int | None = None,
        expected_width: int | None = None,
    ) -> None:
        self.backend = backend
        self.host = str(host)
        self.port = int(port)
        self.expected_height = expected_height
        self.expected_width = expected_width
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._session = _SessionState()
        sig = inspect.signature(self.backend.infer_chunk)
        self._backend_accepts_noise = any(
            (name == "noise" and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))
            or p.kind == inspect.Parameter.VAR_KEYWORD
            for name, p in sig.parameters.items()
        )
        self._srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv_sock.bind((self.host, self.port))
        self._srv_sock.listen(4)
        self._srv_sock.settimeout(0.2)
        self.bound_port = int(self._srv_sock.getsockname()[1])

    def stop(self) -> None:
        self._stop_event.set()

    def close(self) -> None:
        self.stop()
        with contextlib.suppress(OSError):
            self._srv_sock.close()

    def _send_error(self, conn: socket.socket, code: str, message: str) -> None:
        with contextlib.suppress(PolicyWireError):
            send_frame(conn, {"cmd": "ERROR", "error_code": str(code), "message": str(message)})

    def _handle_request(
        self,
        header: dict[str, Any],
        tensors: dict[str, np.ndarray],
    ) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
        cmd = header.get("cmd")
        if cmd == "HELLO":
            meta = dict(self.backend.hello_metadata())
            meta["cmd"] = "OK"
            _validate_hello_response(meta)
            return meta, None

        if cmd == "RESET":
            ep_id = header.get("episode_id")
            epoch = header.get("reset_epoch")
            prompt = header.get("task_prompt", "")
            if not _is_strict_int(ep_id) or not _is_strict_int(epoch) or not isinstance(prompt, str):
                raise PolicyWireProtocolError("RESET requires int episode_id, int reset_epoch, and str task_prompt")
            with self._lock:
                res = dict(self.backend.reset(episode_id=int(ep_id), reset_epoch=int(epoch), task_prompt=prompt))
                self._session.active_episode_id = int(ep_id)
                self._session.active_reset_epoch = int(epoch)
                self._session.last_generation_id = -1
            res.update({"cmd": "OK", "episode_id": int(ep_id), "reset_epoch": int(epoch)})
            return res, None

        if cmd == "STEP_OBS":
            ep_id = header.get("episode_id")
            epoch = header.get("reset_epoch")
            tick = header.get("control_tick")
            gen_id = header.get("generation_id")
            prompt = header.get("task_prompt")
            if (
                not _is_strict_int(ep_id)
                or not _is_strict_int(epoch)
                or not _is_strict_int(tick)
                or not _is_strict_int(gen_id)
            ):
                raise PolicyWireProtocolError(
                    "STEP_OBS requires integer episode_id, reset_epoch, control_tick, generation_id"
                )
            if prompt is not None and not isinstance(prompt, str):
                raise PolicyWireProtocolError("STEP_OBS task_prompt must be str or omitted")

            declared_cams = header.get("camera_names")
            cam_names = tuple(str(c) for c in declared_cams) if declared_cams is not None else CAMERA_NAMES
            if cam_names not in SUPPORTED_CAMERA_SETS:
                raise PolicyWireProtocolError(f"Unsupported camera_names={cam_names}")
            for req_key in ("q_measured_12", "obs_deployable_36d", *(f"image_{c}" for c in cam_names)):
                if req_key not in tensors:
                    raise PolicyWireProtocolError(f"STEP_OBS missing tensor {req_key!r}")

            q_arr, obs_arr, images = validate_step_obs_inputs(
                tensors["q_measured_12"],
                tensors["obs_deployable_36d"],
                {cam: tensors[f"image_{cam}"] for cam in cam_names},
                expected_height=self.expected_height,
                expected_width=self.expected_width,
                camera_names=cam_names,
            )
            has_noise = ("noise" in tensors) or bool(header.get("has_noise", False))
            noise_arr: np.ndarray | None = None
            if has_noise:
                if "noise" not in tensors:
                    raise PolicyWireProtocolError("STEP_OBS has_noise=True but missing 'noise' tensor")
                raw_noise = tensors["noise"]
                if raw_noise.dtype != np.float32:
                    raise PolicyWireProtocolError(
                        f"STEP_OBS 'noise' tensor must have dtype float32, got {raw_noise.dtype}"
                    )
                if raw_noise.ndim != 3 or raw_noise.shape[0] < 1 or raw_noise.shape[1] < 1 or raw_noise.shape[2] < 1:
                    raise PolicyWireProtocolError(
                        f"STEP_OBS 'noise' tensor must have shape (B>=1, C>=1, D>=1), got {raw_noise.shape}"
                    )
                if not np.isfinite(raw_noise).all():
                    raise PolicyWireProtocolError("STEP_OBS 'noise' tensor contains NaN or Inf")
                if not self._backend_accepts_noise:
                    raise PolicyWireProtocolError("Backend does not support noise injection")
                noise_arr = np.ascontiguousarray(raw_noise, dtype=np.float32)

            with self._lock:
                if self._session.active_episode_id is None or self._session.active_reset_epoch is None:
                    raise PolicyWireProtocolError("STEP_OBS received before RESET")
                if int(ep_id) != self._session.active_episode_id or int(epoch) != self._session.active_reset_epoch:
                    raise PolicyWireProtocolError(
                        f"Session mismatch: active=({self._session.active_episode_id}, "
                        f"{self._session.active_reset_epoch}), got=({ep_id}, {epoch})"
                    )
                if int(gen_id) <= self._session.last_generation_id:
                    raise PolicyWireProtocolError(
                        f"Stale or duplicate generation_id={gen_id} (last={self._session.last_generation_id})"
                    )
                t0 = time.perf_counter()
                infer_kwargs: dict[str, Any] = {
                    "episode_id": int(ep_id),
                    "reset_epoch": int(epoch),
                    "control_tick": int(tick),
                    "generation_id": int(gen_id),
                    "q_measured_12": q_arr,
                    "obs_deployable_36d": obs_arr,
                    "images": images,
                    "task_prompt": prompt,
                }
                if has_noise:
                    infer_kwargs["noise"] = noise_arr
                chunk, extra_meta = self.backend.infer_chunk(**infer_kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                chunk_valid = validate_action_chunk(chunk, action_width=ACTION_WIDTH)
                self._session.last_generation_id = int(gen_id)

            resp_meta = dict(extra_meta)
            resp_meta.setdefault("infer_ms", round(elapsed_ms, 3))
            resp_meta.setdefault("relative_action_anchor", "none")
            resp_meta["cmd"] = "OK"
            resp_meta["episode_id"] = int(ep_id)
            resp_meta["reset_epoch"] = int(epoch)
            resp_meta["control_tick"] = int(tick)
            resp_meta["generation_id"] = int(gen_id)
            return resp_meta, {"action_chunk": chunk_valid}

        if cmd == "RESET_BATCH":
            ep_ids = header.get("episode_ids")
            epochs = header.get("reset_epochs")
            prompt = header.get("task_prompt", "")
            if (
                not isinstance(ep_ids, list)
                or not isinstance(epochs, list)
                or not ep_ids
                or len(ep_ids) != len(epochs)
                or not all(_is_strict_int(x) for x in ep_ids)
                or not all(_is_strict_int(x) for x in epochs)
                or not isinstance(prompt, str)
            ):
                raise PolicyWireProtocolError(
                    "RESET_BATCH requires matching non-empty int lists episode_ids/reset_epochs and str task_prompt"
                )
            reset_batch_fn = getattr(self.backend, "reset_batch", None)
            if not callable(reset_batch_fn):
                raise PolicyWireProtocolError("Backend does not support RESET_BATCH")
            with self._lock:
                res = dict(
                    reset_batch_fn(
                        episode_ids=[int(x) for x in ep_ids],
                        reset_epochs=[int(x) for x in epochs],
                        task_prompt=prompt,
                    )
                )
                self._session.active_episode_id = int(ep_ids[0])
                self._session.active_reset_epoch = int(epochs[0])
                self._session.last_generation_id = -1
            res.update({"cmd": "OK", "batch_size": len(ep_ids)})
            return res, None

        if cmd == "STEP_OBS_BATCH":
            ep_ids = header.get("episode_ids")
            epochs = header.get("reset_epochs")
            ticks = header.get("control_ticks")
            gen_id = header.get("generation_id")
            prompt = header.get("task_prompt")
            if (
                not isinstance(ep_ids, list)
                or not isinstance(epochs, list)
                or not isinstance(ticks, list)
                or not ep_ids
                or len(ep_ids) != len(epochs)
                or len(ep_ids) != len(ticks)
                or not all(_is_strict_int(x) for x in ep_ids)
                or not all(_is_strict_int(x) for x in epochs)
                or not all(_is_strict_int(x) for x in ticks)
                or not _is_strict_int(gen_id)
            ):
                raise PolicyWireProtocolError(
                    "STEP_OBS_BATCH requires matching int lists "
                    "episode_ids/reset_epochs/control_ticks and int generation_id"
                )
            infer_batch_fn = getattr(self.backend, "infer_batch", None)
            if not callable(infer_batch_fn):
                raise PolicyWireProtocolError("Backend does not support STEP_OBS_BATCH")
            b = len(ep_ids)
            declared_cams = header.get("camera_names")
            cam_names = tuple(str(c) for c in declared_cams) if declared_cams is not None else CAMERA_NAMES
            if cam_names not in SUPPORTED_CAMERA_SETS:
                raise PolicyWireProtocolError(f"Unsupported camera_names={cam_names}")
            for req_key in ("q_measured_12", "obs_deployable_36d", *(f"image_{c}" for c in cam_names)):
                if req_key not in tensors:
                    raise PolicyWireProtocolError(f"STEP_OBS_BATCH missing tensor {req_key!r}")
            q_arr = _validate_finite_float_array(tensors["q_measured_12"], name="q_measured_12")
            obs_arr = _validate_finite_float_array(tensors["obs_deployable_36d"], name="obs_deployable_36d")
            imgs: dict[str, np.ndarray] = {}
            for cam in cam_names:
                raw_img = np.asarray(tensors[f"image_{cam}"])
                if (
                    raw_img.dtype != np.uint8
                    or raw_img.ndim not in (4, 5)
                    or raw_img.shape[0] != b
                    or raw_img.shape[-1] != 3
                ):
                    raise PolicyWireProtocolError(
                        f"STEP_OBS_BATCH invalid image_{cam}: dtype={raw_img.dtype} shape={raw_img.shape}"
                    )
                imgs[cam] = np.ascontiguousarray(raw_img, dtype=np.uint8)
            noise_arr: np.ndarray | None = None
            has_noise = ("noise" in tensors) or bool(header.get("has_noise", False))
            if has_noise:
                if "noise" not in tensors:
                    raise PolicyWireProtocolError("STEP_OBS_BATCH has_noise=True but missing 'noise'")
                noise_arr = _validate_finite_float_array(tensors["noise"], name="noise")
                if noise_arr.ndim != 3 or noise_arr.shape[0] != b:
                    raise PolicyWireProtocolError(f"STEP_OBS_BATCH invalid noise shape {noise_arr.shape}")
            with self._lock:
                t0 = time.perf_counter()
                chunks, extra_meta = infer_batch_fn(
                    episode_ids=[int(x) for x in ep_ids],
                    reset_epochs=[int(x) for x in epochs],
                    control_ticks=[int(x) for x in ticks],
                    generation_id=int(gen_id),
                    q_measured_12=q_arr,
                    obs_deployable_36d=obs_arr,
                    images=imgs,
                    task_prompt=prompt,
                    noise=noise_arr,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                chunks_valid = _validate_finite_float_array(chunks, name="action_chunks")
                if chunks_valid.ndim != 3 or chunks_valid.shape[0] != b or chunks_valid.shape[2] != ACTION_WIDTH:
                    raise PolicyWireProtocolError(
                        f"infer_batch returned invalid shape {chunks_valid.shape} (expected ({b}, H, {ACTION_WIDTH}))"
                    )
                self._session.last_generation_id = int(gen_id)
            resp_meta = dict(extra_meta)
            resp_meta.setdefault("infer_ms", round(elapsed_ms, 3))
            resp_meta.setdefault("relative_action_anchor", "none")
            resp_meta["cmd"] = "OK"
            resp_meta["batch_size"] = b
            resp_meta["generation_id"] = int(gen_id)
            return resp_meta, {"action_chunks": chunks_valid}

        raise PolicyWireProtocolError(f"Unsupported command {cmd!r}")

    def _serve_connection(self, conn: socket.socket) -> None:
        conn.settimeout(0.3)
        with contextlib.suppress(OSError):
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while not self._stop_event.is_set():
            try:
                header, tensors = recv_frame(conn)
            except PolicyWireTimeoutError:
                continue
            except PolicyWireProtocolError as exc:
                if "Unexpected EOF" in str(exc):
                    return
                self._send_error(conn, "protocol_error", str(exc))
                return
            try:
                resp_header, resp_tensors = self._handle_request(header, tensors)
            except PolicyWireProtocolError as exc:
                self._send_error(conn, "bad_request", str(exc))
                continue
            except Exception as exc:  # pragma: no cover - defensive boundary
                self._send_error(conn, "inference_error", f"{type(exc).__name__}: {exc}")
                continue
            try:
                send_frame(conn, resp_header, resp_tensors)
            except PolicyWireError:
                return

    def serve_forever(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    conn, _addr = self._srv_sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._stop_event.is_set():
                        break
                    raise
                with conn:
                    self._serve_connection(conn)
        finally:
            self.close()


class MockPolicyWireBackend:
    """Deterministic offline backend echoing steered smooth 12D action chunks."""

    def __init__(
        self,
        *,
        policy_type: str = "mock",
        prediction_horizon: int = 32,
        execution_horizon: int = 8,
        noise_scale: float = 0.025,
    ) -> None:
        self.policy_type = str(policy_type)
        self.prediction_horizon = int(prediction_horizon)
        self.execution_horizon = int(execution_horizon)
        self.noise_scale = float(noise_scale)
        self.last_prompt: str = ""
        self.reset_count: int = 0
        self.infer_count: int = 0
        self.last_noise_shape: tuple[int, ...] | None = None

    def hello_metadata(self) -> dict[str, Any]:
        return {
            "policy_type": self.policy_type,
            "policy_path": "mock://deterministic",
            "prediction_horizon": self.prediction_horizon,
            "execution_horizon": self.execution_horizon,
            "action_width": ACTION_WIDTH,
            "action_representation": "absolute_q_target",
            "relative_action_anchor": "none",
            "dtype": "float32",
            "server_vram_mib": 0.0,
            "supports_noise": True,
            "supports_batch": True,
            "noise_shape": [self.prediction_horizon, ACTION_WIDTH],
            "supported_cameras": list(CAMERA_NAMES_4CAM),
        }

    def reset(self, *, episode_id: int, reset_epoch: int, task_prompt: str) -> dict[str, Any]:
        self.last_prompt = str(task_prompt)
        self.reset_count += 1
        return {"status": "ready"}

    def reset_batch(
        self, *, episode_ids: Sequence[int], reset_epochs: Sequence[int], task_prompt: str
    ) -> dict[str, Any]:
        self.last_prompt = str(task_prompt)
        self.reset_count += len(episode_ids)
        return {"status": "ready"}

    def _compute_single_chunk(
        self,
        q_12: np.ndarray,
        obs_36: np.ndarray,
        tick: int,
        noise_2d: np.ndarray | None,
    ) -> np.ndarray:
        h = self.prediction_horizon
        q0 = np.asarray(q_12, dtype=np.float32).reshape(ACTION_WIDTH)
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        phase = float(tick) * 0.05 + float(np.mean(obs_36)) * 0.01
        delta = 0.02 * np.sin(phase + t * np.pi) * np.ones((1, ACTION_WIDTH), dtype=np.float32)
        chunk = q0[None, :] + delta
        if noise_2d is not None:
            flat_n = np.asarray(noise_2d, dtype=np.float32)
            if flat_n.shape == (h, ACTION_WIDTH):
                chunk = chunk + self.noise_scale * flat_n
            else:
                buf = flat_n.reshape(-1)
                tiled = np.resize(buf, (h, ACTION_WIDTH)).astype(np.float32, copy=False)
                chunk = chunk + self.noise_scale * tiled
        return np.ascontiguousarray(chunk, dtype=np.float32)

    def infer_chunk(
        self,
        *,
        episode_id: int,
        reset_epoch: int,
        control_tick: int,
        generation_id: int,
        q_measured_12: np.ndarray,
        obs_deployable_36d: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str | None,
        noise: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self.infer_count += 1
        noise_2d: np.ndarray | None = None
        if noise is not None:
            self.last_noise_shape = tuple(int(d) for d in noise.shape)
            noise_2d = noise[0] if noise.ndim == 3 else noise
        chunk = self._compute_single_chunk(q_measured_12, obs_deployable_36d, control_tick, noise_2d)
        return chunk, {
            "action_representation": "absolute_q_target",
            "relative_action_anchor": "none",
            "server_vram_mib": 0.0,
            "used_noise": bool(noise is not None),
        }

    def infer_batch(
        self,
        *,
        episode_ids: Sequence[int],
        reset_epochs: Sequence[int],
        control_ticks: Sequence[int],
        generation_id: int,
        q_measured_12: np.ndarray,
        obs_deployable_36d: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str | None,
        noise: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        b = len(episode_ids)
        self.infer_count += b
        if noise is not None:
            self.last_noise_shape = tuple(int(d) for d in noise.shape)
        chunks = []
        for i in range(b):
            q_i = q_measured_12[i, -1] if q_measured_12.ndim == 3 else q_measured_12[i]
            o_i = obs_deployable_36d[i, -1] if obs_deployable_36d.ndim == 3 else obs_deployable_36d[i]
            n_i = noise[i] if noise is not None else None
            chunks.append(self._compute_single_chunk(q_i, o_i, int(control_ticks[i]), n_i))
        return np.stack(chunks, axis=0), {
            "action_representation": "absolute_q_target",
            "relative_action_anchor": "none",
            "server_vram_mib": 0.0,
            "used_noise": bool(noise is not None),
        }


class MockPolicyWireServer:
    """Threaded loopback mock Protocol v1 server for CPU unit/integration tests."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        prediction_horizon: int = 32,
        execution_horizon: int = 8,
        expected_height: int | None = None,
        expected_width: int | None = None,
        policy_type: str = "mock",
    ) -> None:
        self.backend = MockPolicyWireBackend(
            policy_type=policy_type,
            prediction_horizon=prediction_horizon,
            execution_horizon=execution_horizon,
        )
        self.server = PolicyWireServer(
            self.backend,
            host=host,
            port=port,
            expected_height=expected_height,
            expected_width=expected_width,
        )
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self.server.host

    @property
    def port(self) -> int:
        return self.server.bound_port

    @property
    def bound_port(self) -> int:
        return self.server.bound_port

    @property
    def endpoint(self) -> str:
        return f"{self.host}:{self.port}"

    def start(self) -> MockPolicyWireServer:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(target=self.server.serve_forever, name="mock-policy-wire-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.server.close()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> MockPolicyWireServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def derive_flow_seed(master: int, case_id: str, replicate: int, control_tick: int) -> int:
    """Derive per-call 63-bit deterministic seed using ``blake2b(digest_size=8)``."""
    import hashlib

    raw = json.dumps(
        ["so101-flow-v1", int(master), str(case_id), int(replicate), int(control_tick)],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big") & ((1 << 63) - 1)


def parse_endpoint(endpoint: str | None) -> tuple[str, str, int]:
    """Parse ``tcp://host:port`` or ``host:port`` into ``(scheme, host, port)``."""
    raw = str(endpoint or "").strip()
    if not raw:
        raise ValueError("Policy endpoint must be non-empty")
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
    else:
        scheme, rest = "tcp", raw
    if ":" not in rest:
        raise ValueError(f"Expected host:port in endpoint {endpoint!r}")
    host, port_str = rest.rsplit(":", 1)
    return scheme.lower(), host.strip("[]"), int(port_str)


__all__ = [
    "DEFAULT_IMAGE_HEIGHT",
    "DEFAULT_IMAGE_WIDTH",
    "MAX_BATCH_PAYLOAD_BYTES",
    "MAX_HEADER_BYTES",
    "MAX_PAYLOAD_BYTES",
    "PROTOCOL_VERSION",
    "MockPolicyWireBackend",
    "MockPolicyWireServer",
    "PolicyInferenceBackend",
    "PolicyWireClient",
    "PolicyWireError",
    "PolicyWireProtocolError",
    "PolicyWireServer",
    "PolicyWireTimeoutError",
    "derive_flow_seed",
    "encode_message",
    "parse_endpoint",
    "recv_frame",
    "resolve_camera_names",
    "send_frame",
    "validate_action_chunk",
    "validate_step_obs_inputs",
]
