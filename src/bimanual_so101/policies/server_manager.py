"""ACT & Diffusion PolicyWire v1 subprocess server manager (no external VLA/WAM/RL/MCP)."""

from __future__ import annotations

import contextlib
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import REPO_ROOT, resolve_lerobot_python
from bimanual_so101.policies.policy_wire import PolicyWireClient
from bimanual_so101.sim.gpu_guard import reap_owned_child_group

ALLOWED_POLICY_TYPES: tuple[str, ...] = ("auto", "diffusion", "act", "cosmos3_edge")
SERVE_SCRIPT_PATH: Path = REPO_ROOT / "scripts" / "serve_policy.py"


def build_policy_server_command(
    *,
    policy_type: str,
    policy_path: str | Path,
    subfolder: str | None = None,
    host: str = "127.0.0.1",
    port: int = 5557,
    execution_horizon: int = 8,
    dtype: str = "float32",
    device: str = "cuda:0",
    flow_seed: int | None = 0,
    lerobot_python: str | Path | None = None,
    mock_cpu: bool = False,
    cosmos_hub_cache: str | Path | None = None,
    cosmos_manifest_sha: str | None = None,
) -> list[str]:
    """Build command line launching the isolated ``scripts/serve_policy.py`` server."""
    ptype = str(policy_type).strip().lower()
    if ptype not in ALLOWED_POLICY_TYPES:
        raise ValueError(f"Unsupported policy_type {policy_type!r}; expected one of {ALLOWED_POLICY_TYPES}")
    py = resolve_lerobot_python(lerobot_python)
    if ptype == "cosmos3_edge":
        if mock_cpu or not cosmos_hub_cache or not cosmos_manifest_sha or dtype != "bfloat16" or execution_horizon != 8 or flow_seed != 0 or host != "127.0.0.1" or device != "cuda:0":
            raise ValueError("Cosmos requires separately qualified EMA manifest, pinned cache and exact standalone serving contract")
        cmd = [py, str(REPO_ROOT/"scripts/serve_cosmos_portable.py"), "--policy-path",str(policy_path),"--hub-cache",str(cosmos_hub_cache),"--expected-manifest-sha",str(cosmos_manifest_sha),"--host",host,"--port",str(port),"--execution-horizon","8","--device",device,"--dtype",dtype,"--flow-seed","0"]
        if subfolder:cmd.extend(["--subfolder",str(subfolder)])
        return cmd
    if cosmos_hub_cache is not None or cosmos_manifest_sha is not None:raise ValueError("Cosmos-only serving arguments")
    cmd = [
        py,
        str(SERVE_SCRIPT_PATH),
        "--policy-type",
        ptype,
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--execution-horizon",
        str(int(execution_horizon)),
        "--dtype",
        str(dtype),
        "--device",
        str(device),
    ]
    if mock_cpu:
        cmd.append("--mock-cpu")
    else:
        cmd.extend(["--policy-path", str(policy_path)])
        if subfolder:
            cmd.extend(["--subfolder", str(subfolder)])
    if flow_seed is not None:
        cmd.extend(["--flow-seed", str(int(flow_seed))])
    return cmd


def verify_policywire_endpoint(
    host: str,
    port: int,
    *,
    timeout_s: float = 60.0,
    poll_s: float = 0.25,
    expected_policy_type: str | None = None,
) -> dict[str, Any]:
    """Poll until a PolicyWire v1 server accepts ``HELLO`` and validate policy type."""
    deadline = time.monotonic() + float(timeout_s)
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with PolicyWireClient(host=host, port=int(port), timeout_s=5.0) as client:
                info = client.hello()
            if expected_policy_type and expected_policy_type != "auto":
                got = str(info.get("policy_type", "")).lower()
                if got and got != expected_policy_type.lower():
                    raise RuntimeError(
                        f"PolicyWire HELLO policy_type mismatch: got {got!r}, expected {expected_policy_type!r}"
                    )
            return info
        except Exception as exc:
            last_err = exc
            time.sleep(float(poll_s))
    raise TimeoutError(f"Timed out waiting for PolicyWire server at {host}:{port}: {last_err}")


@contextlib.contextmanager
def managed_policy_server(
    cmd: list[str],
    *,
    host: str = "127.0.0.1",
    port: int = 5557,
    ready_timeout_s: float = 120.0,
    expected_policy_type: str | None = None,
) -> Iterator[tuple[subprocess.Popen[str], dict[str, Any]]]:
    """Start an owned policy server subprocess in its own session, await ``HELLO``, and reap PGID."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        info = verify_policywire_endpoint(
            host,
            port,
            timeout_s=ready_timeout_s,
            expected_policy_type=expected_policy_type,
        )
        yield proc, info
    finally:
        reap_owned_child_group(proc, term_seconds=10.0, kill_seconds=5.0)


__all__ = [
    "ALLOWED_POLICY_TYPES",
    "SERVE_SCRIPT_PATH",
    "build_policy_server_command",
    "managed_policy_server",
    "verify_policywire_endpoint",
]
