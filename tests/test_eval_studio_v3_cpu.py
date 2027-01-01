"""Pure-CPU unit & HTTP integration tests for Eval Studio v3 (strict read-only path jail)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from bimanual_so101.studio import DataRoot, PathJailError, create_server, resolve_jailed
from bimanual_so101.studio.ranges import RangeNotSatisfiable, parse_range

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_runs_and_videos(tmp_path: Path) -> tuple[Path, Path]:
    runs = tmp_path / "runs"
    vids = tmp_path / "videos"
    runs.mkdir()
    vids.mkdir()

    # Copy shipped verified results/ JSONs
    for fp in (REPO_ROOT / "results").glob("*.json"):
        (runs / fp.name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")

    # Add a dev4 receipt to confirm default locked40-only hides it.
    dev_dir = runs / "dev4_smoke"
    dev_dir.mkdir()
    (dev_dir / "receipt.json").write_text(
        json.dumps(
            {
                "split": "dev4",
                "checkpoint": "xvla_stage8k",
                "results": [
                    {"seed": 962100 + i, "randomized": i >= 2, "real_world_passed": i < 3, "retreat_bonus": i < 3, "strict_passed": i < 3}
                    for i in range(4)
                ],
            }
        ),
        encoding="utf-8",
    )

    # Synthetic MP4 bytes + disallowed .py file (+ symlink escape when OS permits symlinks)
    (vids / "cosmos_seed5002_nom.mp4").write_bytes(b"0123456789ABCDEF" * 32)
    (vids / "secret.py").write_text("print('no')", encoding="utf-8")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"OUTSIDE_SECRET")
    try:
        (vids / "escape.mp4").symlink_to(outside)
    except OSError:
        # Unprivileged Windows accounts lack symlink privilege (WinError 1314).
        pass
    return runs, vids


def test_pathjail_rejects_traversal_symlink_nul_and_suffix(tmp_path: Path) -> None:
    runs, vids = _make_sample_runs_and_videos(tmp_path)
    root = DataRoot.from_path("v0", "videos", vids)

    # Valid file resolves inside jail
    ok = resolve_jailed("cosmos_seed5002_nom.mp4", [root], allowed_suffixes=(".mp4",))
    assert ok.name == "cosmos_seed5002_nom.mp4"

    # Traversal, NUL byte, absolute outside path, disallowed suffix run unconditionally on all OSes.
    for bad in ("../outside.mp4", "cosmos_seed5002_nom.mp4\x00.png", str(tmp_path / "outside.mp4"), "secret.py"):
        with pytest.raises(PathJailError):
            resolve_jailed(bad, [root], allowed_suffixes=(".mp4",))


def test_pathjail_rejects_symlink_escape(tmp_path: Path) -> None:
    _, vids = _make_sample_runs_and_videos(tmp_path)
    if not (vids / "escape.mp4").is_symlink():
        pytest.skip("Symlink creation requires elevated privilege or Developer Mode on Windows (WinError 1314)")
    root = DataRoot.from_path("v0", "videos", vids)
    with pytest.raises(PathJailError):
        resolve_jailed("escape.mp4", [root], allowed_suffixes=(".mp4",))


def test_parse_range_rfc7233() -> None:
    assert parse_range("", 100) is None
    assert parse_range("bytes=0-9", 100) == (0, 9)
    assert parse_range("bytes=90-", 100) == (90, 99)
    assert parse_range("bytes=-10", 100) == (90, 99)
    with pytest.raises(RangeNotSatisfiable):
        parse_range("bytes=100-110", 100)
    with pytest.raises(RangeNotSatisfiable):
        parse_range("bytes=20-10", 100)


def test_studio_http_endpoints_security_filter_compare_range_and_export(tmp_path: Path) -> None:
    runs, vids = _make_sample_runs_and_videos(tmp_path)
    srv, state = create_server([runs], [vids], host="127.0.0.1", port=0)
    port = state.port
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _req(path: str, method: str = "GET", headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
        req = urllib.request.Request(base + path, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers), err.read()

    try:
        # 200 smoke checks across UI + static assets + health + sources
        for route in ("/", "/static/styles.css", "/static/app.js", "/api/health", "/api/sources"):
            code, _, body = _req(route)
            assert code == 200, f"{route} returned {code}"
            assert body

        # GET/HEAD-only enforcement (POST/PUT/DELETE/PATCH -> 405)
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            code, hdrs, _ = _req("/api/runs", method=method)
            assert code == 405, f"{method} returned {code}"
            assert hdrs.get("Allow") == "GET, HEAD"
        code_head, _, body_head = _req("/api/health", method="HEAD")
        assert code_head == 200 and body_head == b""

        # Default locked40_only=1 hides dev4 and dev8 runs
        code, _, body = _req("/api/runs")
        assert code == 200
        data = json.loads(body)
        assert data["locked40_only"] is True
        assert all(r["is_locked40"] for r in data["runs"])
        assert data["count"] >= 4  # Cosmos, Diffusion x4, SmolVLA x3, ACT v2, ACT 32K

        # Opt-in locked40_only=0 includes dev4/dev8
        code, _, body = _req("/api/runs?locked40_only=0")
        all_data = json.loads(body)
        assert all_data["count"] > data["count"]
        assert any(r["split"] == "dev4" for r in all_data["runs"])

        # Champions-only returns at most 1 per policy_family
        code, _, body = _req("/api/runs?locked40_only=1&champions_only=1")
        champs = json.loads(body)["runs"]
        fams = [r["policy_family"] for r in champs]
        assert len(fams) == len(set(fams))
        assert {"cosmos3_edge", "diffusion", "smolvla", "act", "xvla"}.issubset(set(fams))

        # Every champion run carries all 40 per_seed outcomes + structured training_recipe
        for c in champs:
            assert len(c["seeds"]) == 40, f"{c['id']} expected 40 seeds, got {len(c['seeds'])}"
            assert c["training_recipe"].get("architecture"), f"{c['id']} missing training_recipe.architecture"
            assert c["training_recipe"].get("key_factors"), f"{c['id']} missing training_recipe.key_factors"

        # Cosmos 36K leads at rw_basket 36/40 (90.0%) > rw_retreat 34/40 (85.0%) > strict1050 32/40 (80.0%)
        code, _, body = _req("/api/runs?locked40_only=1")
        all_locked = json.loads(body)["runs"]
        assert all_locked[0]["checkpoint_id"] == "cosmos3_edge_r32_036k_ema"
        assert all_locked[0]["rw_basket"]["passed"] == 36
        assert all_locked[0]["rw_retreat"]["passed"] == 34
        assert all_locked[0]["strict1050"]["passed"] == 32

        # Strict VRAM separation: Diffusion 28K eval VRAM MUST be 15,678 MiB (NOT 18,050 training VRAM!)
        diff28 = next(r for r in all_locked if r["checkpoint_id"] == "diffusion_028000_ema")
        assert diff28["eval_peak_vram_mib"] == 15678.0
        assert diff28["peak_vram_mib"] == 15678.0
        assert diff28["train_total_gpu_mib"] == 18050.0

        # Exact per-checkpoint recipes — ZERO family fallback inheritance, ZERO wrong eval/train commands!
        by_cid = {r["checkpoint_id"]: r for r in all_locked}
        assert by_cid["cosmos3_edge_r32_036k_ema"]["training_recipe"]["optimizer_updates"] == 36000
        assert "--warm-start-ema" in by_cid["cosmos3_edge_r32_036k_ema"]["training_recipe"]["train_cmd"]
        assert by_cid["cosmos3_edge_r32_032000_ema"]["training_recipe"]["optimizer_updates"] == 32000
        assert by_cid["cosmos3_edge_r32_040k_ema"]["training_recipe"] is None
        assert by_cid["smolvla_032000_ema"]["training_recipe"]["optimizer_updates"] == 32000
        assert "--model smolvla" in by_cid["smolvla_032000_ema"]["training_recipe"]["train_cmd"]
        assert "--policy-type diffusion" not in by_cid["smolvla_032000_ema"]["training_recipe"]["eval_cmd"]
        assert by_cid["smolvla_048000_ema"]["training_recipe"] is None
        assert by_cid["smolvla_016000_ema"]["rw_basket"]["passed"] == 15
        assert by_cid["smolvla_016000_ema"]["rw_retreat"]["passed"] == 13
        assert by_cid["xvla_v5_12k_ema"]["training_recipe"]["optimizer_updates"] == 12000
        assert "PowerEMA" in by_cid["xvla_v5_12k_ema"]["training_recipe"]["ema"]
        assert "lerobot-train" in by_cid["xvla_v5_12k_ema"]["training_recipe"]["train_cmd"]
        assert "--policy-type diffusion" not in by_cid["xvla_v5_12k_ema"]["training_recipe"]["eval_cmd"]
        assert by_cid["xvla_auto_008000"]["training_recipe"] is None
        assert by_cid["diffusion_016000_ema"]["training_recipe"] is None

        # Verify UI renders Basket primary + +retreat sub-label + separated VRAM
        code, _, body = _req("/static/app.js")
        assert code == 200 and b"+retreat" in body and b"fmtTaskCompletionCell" in body
        assert b"Exact recipe unavailable for this historical checkpoint." in body

        # Health version bumped to 3.1
        code, _, body = _req("/api/health")
        assert code == 200 and json.loads(body)["version"] == "3.1"

        # Single run detail + compare endpoint
        ids = [r["id"] for r in champs[:3]]
        code, _, body = _req(f"/api/runs/{ids[0]}")
        assert code == 200 and json.loads(body)["id"] == ids[0]
        code, _, body = _req(f"/api/compare?ids={','.join(ids)}")
        assert code == 200 and json.loads(body)["count"] == 3

        # Sources subdir escape rejected (403)
        code, _, _ = _req("/api/sources?subdir=../../etc")
        assert code == 403

        # Media HTTP Range 206 streaming + traversal/symlink/suffix rejection (403)
        code, hdrs, body = _req("/api/media?root=videos-0&path=cosmos_seed5002_nom.mp4", headers={"Range": "bytes=0-15"})
        assert code == 206 and body == b"0123456789ABCDEF"
        assert hdrs.get("Content-Range", "").startswith("bytes 0-15/")
        bad_media = ["../outside.mp4", "secret.py"]
        if (vids / "escape.mp4").is_symlink():
            bad_media.append("escape.mp4")
        for bad in bad_media:
            code, _, _ = _req(f"/api/media?root=videos-0&path={bad}")
            assert code == 403, f"expected 403 for {bad}, got {code}"

        # Export standalone HTML & Markdown
        code, hdrs, body = _req("/api/export/html?locked40_only=1")
        assert code == 200 and b"SO-101 Data Factory" in body and b"Cosmos3-Edge R32" in body
        assert "attachment" in hdrs.get("Content-Disposition", "")
        code, _, body = _req("/api/export/markdown?locked40_only=1")
        assert code == 200 and b"RW1650 Basket-Placement Success" in body and b"Retreat-Inclusive" in body
    finally:
        srv.shutdown()
        srv.server_close()


def test_factory_studio_cli_dry_run_and_export_html(tmp_path: Path) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    p_dry = subprocess.run(
        [sys.executable, "scripts/factory.py", "studio", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    info = json.loads(p_dry.stdout)
    assert info["op"] == "studio" and info["read_only"] is True and info["gpu_touched"] is False

    out_html = tmp_path / "snapshot.html"
    p_exp = subprocess.run(
        [sys.executable, "scripts/factory.py", "studio", "--export-html", str(out_html)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    rec = json.loads(p_exp.stdout)
    assert rec["ok"] is True and rec["locked40_count"] >= 4 and out_html.is_file()
    txt = out_html.read_text(encoding="utf-8")
    assert "Cosmos3-Edge R32" in txt and "SmolVLA 32K EMA" in txt and "Diffusion 28K EMA" in txt


def test_studio_video_isolation_per_seed_stages_and_recipe_integrity() -> None:
    from bimanual_so101.studio.scanner import scan_sources

    runs_roots = [DataRoot.from_path("runs-0", "runs", REPO_ROOT / "results", "results")]
    vids_roots = [DataRoot.from_path("videos-0", "videos", REPO_ROOT / "assets" / "media" / "eval", "eval")]
    runs, _ = scan_sources(runs_roots, vids_roots)
    by_cid = {r.checkpoint_id: r for r in runs if r.is_locked40}

    # 1. Exact video isolation: 5 champions get bundled GIFs; ALL 11 non-champion/historical runs get videos == []
    champs = {
        "cosmos3_edge_r32_036k_ema",
        "diffusion_028000_ema",
        "smolvla_032000_ema",
        "xvla_v5_12k_ema",
        "act_adaptive_v2_d1792000_u018667_ema",
    }
    for cid, r in by_cid.items():
        if cid in champs:
            assert len(r.videos) >= 2, f"expected champion GIFs for {cid}"
        else:
            assert r.videos == [], f"non-champion {cid} falsely inherited videos: {r.videos}"

    # 2. Cosmos 36K & 40K true per_seed stages and rw_basket vs rw_retreat
    c36 = by_cid["cosmos3_edge_r32_036k_ema"]
    assert c36.rw_basket.passed == 36 and c36.rw_retreat.passed == 34 and c36.strict1050.passed == 32
    assert sum(1 for s in c36.seeds if s["pickup"]) == 36
    assert sum(1 for s in c36.seeds if s["handover"]) == 36
    for sid in (5106, 5117):
        srow = next(s for s in c36.seeds if s["seed"] == sid)
        assert srow["rw_basket"] is True and srow["rw_retreat"] is False

    c40 = by_cid["cosmos3_edge_r32_040k_ema"]
    assert sum(1 for s in c40.seeds if s["pickup"]) == 33
    assert sum(1 for s in c40.seeds if s["handover"]) == 31

    # 3. Diffusion latency directly from JSON (no hardcoded fallback) & VRAM separation
    diff = by_cid["diffusion_028000_ema"]
    assert diff.eval_peak_vram_mib == 15678.0 and diff.train_total_gpu_mib == 18050.0
    assert diff.latency_ms["mean_ms"] == 56.51

    # 4. X-VLA VRAM matches real log (driver total GPU MiB not recorded) & ZERO nonexistent script names / invalid --policy-type flags
    xv = by_cid["xvla_v5_12k_ema"]
    assert xv.train_pytorch_mem_gb == 24.53 and xv.train_total_gpu_mib is None
    for cid, r in by_cid.items():
        if r.training_recipe is None:
            continue
        blob = json.dumps(r.training_recipe)
        for bad in ("train_v5_ema12k.py", "serve_xvla_v5.py", "--policy-type smolvla", "--policy-type xvla", "--peft.adapter_path"):
            assert bad not in blob, f"stale/invalid command token {bad!r} in {cid}"
