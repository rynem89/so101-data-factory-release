"""CPU adapter tests using REAL H.264 MP4s (ffmpeg/ffprobe), real read-only manifests, and negative probes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bimanual_so101.data.clean100_manifest import (
    EXPECTED_CLEAN100_EPISODES,
    EXPECTED_CLEAN100_FRAMES,
    EXPECTED_CLEAN100_SHA256_FILES,
    load_clean100_manifest,
    load_clean100_sha256_manifest,
    sha256_file,
)
from bimanual_so101.data.lerobot_v3_exporter import PROJECT1_CAMERA_KEYS, export_lerobot_v3_category
from bimanual_so101.factory import (
    PI05_CAMERA_RENAME_MAP,
    RECOVERY_STAGE_PENDING_STATUS,
    RecoveryStageSpec,
    audit_cosmos3_dwell_and_aliasing,
    compute_cosmos3_canvas_geometry,
    export_cosmos3_wam_manifest,
    export_groot_v21_dataset,
    export_pi05_rel_cs50_view,
    get_model_adapter,
    plan_recovery_round,
    validate_act_dataset,
    validate_diffusion_dataset,
    validate_lerobot_v3_source,
    validate_recovery_candidate_traces,
    verify_cosmos3_wam_manifest,
    verify_groot_v21_dataset,
    verify_pi05_rel_cs50_view,
    verify_pi05_relative_roundtrip,
)
from bimanual_so101.policies.act_recipe import compute_complete_episode_windows

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_real_mp4_lerobot_v3(
    base_dir: Path,
    *,
    num_eps: int = 2,
    ep_len: int = 60,
    img_hw: tuple[int, int] = (64, 64),
    task_prompt: str | None = None,
    leaky_36d: bool = False,
    allow_video_stub: bool = False,
) -> Path:
    rng = np.random.default_rng(123)
    h, w = img_hw
    episodes = []
    for ei in range(num_eps):
        q = np.cumsum(rng.normal(0.0, 0.004, size=(ep_len, 12)), axis=0).astype(np.float32)
        q[:, 5] = np.clip(q[:, 5] + 0.35, 0.02, 0.75)
        q[:, 11] = np.clip(q[:, 11] + 0.35, 0.02, 0.75)
        qd = np.zeros_like(q)
        act = q.copy()
        act[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]] += rng.normal(0.0, 0.008, size=(ep_len, 10)).astype(np.float32)
        act[:, 5] = np.clip(q[:, 5] + 0.01, 0.02, 0.75)
        act[:, 11] = np.clip(q[:, 11] + 0.01, 0.02, 0.75)
        prev_cmd = act.copy() if leaky_36d else np.vstack([q[:1], act[:-1]])
        steps = []
        for t in range(ep_len):
            img = np.full((h, w, 3), 80 + ei * 20 + (t % 40), dtype=np.uint8)
            steps.append(
                {
                    "observation.state": q[t],
                    "observation.state_deployable_36d": np.concatenate([q[t], qd[t], prev_cmd[t]]),
                    "action": act[t],
                    "action.delta_norm_12": act[t] - (q[t - 1] if t > 0 else q[0]),
                    "images": {cam: img for cam in PROJECT1_CAMERA_KEYS},
                }
            )
        episodes.append({"episode_index": ei, "accepted": True, "steps": steps})
    kwargs = dict(
        camera_keys=PROJECT1_CAMERA_KEYS,
        video_backend="stub" if allow_video_stub else "ffmpeg",
        allow_video_stub=allow_video_stub,
    )
    if task_prompt is not None:
        kwargs["task_prompt"] = task_prompt
    res = export_lerobot_v3_category(episodes, base_dir, "nominal", **kwargs)
    return Path(res["output_dir"])


def _run_factory_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    return subprocess.run(
        [sys.executable, "scripts/so101_factory.py", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
    )


def test_real_mp4_all_five_adapters_and_negative_probes(tmp_path: Path) -> None:
    assert shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required for real media tests"
    ds = _make_real_mp4_lerobot_v3(tmp_path / "src_real", num_eps=2, ep_len=60)

    # All VLA/WAM adapters MUST be honestly labeled experimental_cpu_contract_only!
    for aid in ("pi05_rel_cs50_vla", "groot_n17_v21_vla", "cosmos3_wam_contract"):
        assert get_model_adapter(aid).qualification.status == "experimental_cpu_contract_only"
        assert get_model_adapter(aid).bundles_training_stack is False

    # 1. ACT & Diffusion worked-example validators on real MP4s.
    act = validate_act_dataset(ds, require_causal_36d=True)
    assert act["ok"] is True and act["media_files_verified"] == 6
    assert act["valid_anchor_frames"] == 2 * (60 - 29)
    assert act["complete_unpadded_windows"] == 2 * (60 - 29)
    diff = validate_diffusion_dataset(ds, require_causal_36d=True)
    assert diff["ok"] is True
    assert diff["valid_anchor_frames"] == 2 * (60 - 7)
    assert diff["complete_unpadded_windows"] == 2 * (60 - 31)

    # 2. Pi0.5: copy-only, symlink refused, ACTUAL relative parquet transform, ACTUAL camera rename, [cs, 12] stats, roundtrip!
    with pytest.raises(ValueError, match="symlink/hardlink"):
        export_pi05_rel_cs50_view(ds, tmp_path / "pi05_sym", chunk_size=50, link_mode="symlink")
    pi_out = tmp_path / "pi05_real"
    exp_pi = export_pi05_rel_cs50_view(ds, pi_out, chunk_size=50, link_mode="copy")
    assert exp_pi["ok"] is True and exp_pi["sentinel"]["actions_transformed_in_parquet"] is True
    assert exp_pi["sentinel"]["cameras_renamed_in_output"] is True
    ver_pi = verify_pi05_rel_cs50_view(pi_out, source_dir=ds)
    assert ver_pi["ok"] is True and ver_pi["roundtrip_max_err_rad"] < 1e-5
    assert ver_pi["renamed_cameras"] == sorted(PI05_CAMERA_RENAME_MAP.values())
    # Regression: tampered pi05_rel_horizon_stats.json rejected EVEN with updated sentinel SHA!
    pi_tampered = tmp_path / "pi05_tampered_h"
    shutil.copytree(pi_out, pi_tampered)
    hp = pi_tampered / "meta" / "pi05_rel_horizon_stats.json"
    hdoc = json.loads(hp.read_text(encoding="utf-8"))
    hdoc["action_relative_per_horizon"]["mean"][0][0] += 0.25
    hp.write_text(json.dumps(hdoc, indent=2), encoding="utf-8")
    sp = pi_tampered / "meta" / "rel_cs50_stats_sentinel.json"
    sdoc = json.loads(sp.read_text(encoding="utf-8"))
    sdoc["horizon_stats_sha256"] = sha256_file(hp)
    sp.write_text(json.dumps(sdoc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="per-horizon stats"):
        verify_pi05_rel_cs50_view(pi_tampered, source_dir=ds)
    with pytest.raises(ValueError, match="Double-subtraction"):
        export_pi05_rel_cs50_view(pi_out, tmp_path / "pi05_double", chunk_size=50, link_mode="copy")
    # Also verify algebraic roundtrip helper directly.
    rng = np.random.default_rng(7)
    assert verify_pi05_relative_roundtrip(rng.normal(0, 0.2, (60, 12)), rng.normal(0, 0.2, (60, 12)), chunk_size=50)["ok"] is True

    # 3. GR00T N1.7 v2.1: copy-only, required [40, 12] horizon stats, deep parquet/MP4/stats verify!
    with pytest.raises(ValueError, match="symlink/hardlink"):
        export_groot_v21_dataset(ds, tmp_path / "groot_hl", video_mode="hardlink", rel_horizon=40)
    with pytest.raises(ValueError, match="horizon"):
        export_groot_v21_dataset(ds, tmp_path / "groot_too_short", video_mode="copy", rel_horizon=90)
    gr_out = tmp_path / "groot_real"
    assert export_groot_v21_dataset(ds, gr_out, video_mode="copy", rel_horizon=40)["ok"] is True
    ver_gr = verify_groot_v21_dataset(gr_out)
    assert ver_gr["ok"] is True and ver_gr["rel_horizon"] == 40
    # Tamper parquet -> deep verifier MUST reject!
    gr_bad = tmp_path / "groot_tampered"
    shutil.copytree(gr_out, gr_bad)
    ep0_p = gr_bad / "data/chunk-000/episode_000000.parquet"
    tbl = pq.read_table(ep0_p)
    bad_a = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
    bad_a[0, 0] += 0.25
    tbl_bad = tbl.set_column(tbl.schema.get_field_index("action"), "action", pa.array(bad_a.tolist(), type=pa.list_(pa.float32(), 12)))
    pq.write_table(tbl_bad, ep0_p)
    with pytest.raises(ValueError, match="stats"):
        verify_groot_v21_dataset(gr_bad)

    # 4. Cosmos3 WAM: padded canvas tier cliff, arm-only dwell, registered prompt verified, CLI defaults chunk_size=16!
    g256 = compute_cosmos3_canvas_geometry((256, 256), chunk_size=16)
    g320 = compute_cosmos3_canvas_geometry((320, 320), chunk_size=16)
    assert g256["tier"] == "256" and g256["canvas_hw"] == [320, 192]
    assert g320["tier"] == "480" and g320["canvas_hw"] == [768, 512]
    assert g320["canvas_pixels"] > g256["canvas_pixels"]
    assert audit_cosmos3_dwell_and_aliasing(ds, chunk_size=16)["episodes_audited"] == 2
    cos_out = tmp_path / "cosmos3_cli"
    cli_cos = _run_factory_cli(
        "export-adapter", "--adapter", "cosmos3_wam_contract",
        "--dataset-dir", str(ds), "--out-dir", str(cos_out), "--view-size", "256x256", "--json",
    )
    assert cli_cos.returncode == 0, cli_cos.stderr + cli_cos.stdout
    assert json.loads(cli_cos.stdout)["export"]["contract"]["canvas_geometry"]["latent_grid_thw"][0] == 5  # 1 + 16//4
    assert verify_cosmos3_wam_manifest(cos_out, source_dir=ds)["ok"] is True

    # Unknown task prompt in Cosmos3 MUST fail closed (never falls back to cube handover prompt)!
    ds_unk = _make_real_mp4_lerobot_v3(
        tmp_path / "src_unknown_task", num_eps=1, ep_len=60, task_prompt="Make an espresso and wipe the counter."
    )
    with pytest.raises(ValueError, match="Unknown/unregistered task prompt"):
        export_cosmos3_wam_manifest(ds_unk, tmp_path / "cosmos3_unk")


def test_adapter_source_negative_probes_and_legacy_36d_mode(tmp_path: Path) -> None:
    # 1. Stub text videos MUST be rejected!
    ds_stub = _make_real_mp4_lerobot_v3(tmp_path / "src_stub", num_eps=1, ep_len=60, allow_video_stub=True)
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_lerobot_v3_source(ds_stub)

    # 2. Leaky 36D rejected by default, permitted ONLY with explicit legacy_clean100_36d_mode=True.
    ds_leak = _make_real_mp4_lerobot_v3(tmp_path / "src_leak", num_eps=1, ep_len=60, leaky_36d=True)
    with pytest.raises(ValueError, match="same_tick_leak"):
        validate_act_dataset(ds_leak)
    leg = validate_act_dataset(ds_leak, legacy_clean100_36d_mode=True)
    assert leg["ok"] is True and leg["legacy_clean100_36d_mode"] is True and leg["repaired_identity_claimed"] is False

    # 3. Bad joint order rejected.
    ds_good = _make_real_mp4_lerobot_v3(tmp_path / "src_bad_order", num_eps=1, ep_len=60)
    info_p = ds_good / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    info["features"]["action"]["names"] = list(reversed(info["features"]["action"]["names"]))
    info_p.write_text(json.dumps(info, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="joint names mismatch"):
        validate_lerobot_v3_source(ds_good)

    # 4. Degree-scaled values (unit corruption) rejected.
    ds_deg = _make_real_mp4_lerobot_v3(tmp_path / "src_deg", num_eps=1, ep_len=60)
    dp = ds_deg / "data/chunk-000/file-000.parquet"
    t = pq.read_table(dp)
    deg_a = np.asarray(t["action"].to_pylist(), dtype=np.float32) * 57.3
    t2 = t.set_column(t.schema.get_field_index("action"), "action", pa.array(deg_a.tolist(), type=pa.list_(pa.float32(), 12)))
    pq.write_table(t2, dp)
    with pytest.raises(ValueError, match="radian limits"):
        validate_lerobot_v3_source(ds_deg)

    # 5. Reserved seed contamination (eval 5000 / dev 962100) rejected.
    ds_seed = _make_real_mp4_lerobot_v3(tmp_path / "src_seed", num_eps=1, ep_len=60)
    with pytest.raises(ValueError, match="reserved/eval/holdout seeds"):
        validate_lerobot_v3_source(ds_seed, episode_seeds=[962100])
    with pytest.raises(ValueError, match="reserved/eval/holdout seeds"):
        validate_lerobot_v3_source(ds_seed, episode_seeds=[5000])

    # 6. Corrupt / truncated MP4 rejected.
    ds_bad_mp4 = _make_real_mp4_lerobot_v3(tmp_path / "src_bad_mp4", num_eps=1, ep_len=60)
    mp4_p = ds_bad_mp4 / "videos/observation.images.overview/chunk-000/file-000.mp4"
    mp4_p.write_bytes(b"corrupted_mp4_bytes")
    with pytest.raises(ValueError):
        validate_lerobot_v3_source(ds_bad_mp4)

    # 7. Regression: interleaved episode global index in LeRobot v3 source rejected.
    ds_interleaved = _make_real_mp4_lerobot_v3(tmp_path / "src_interleaved", num_eps=2, ep_len=60)
    ip = ds_interleaved / "data/chunk-000/file-000.parquet"
    it = pq.read_table(ip)
    gi_arr = np.asarray(it["index"].to_pylist(), dtype=np.int64)
    # Swap global index between frame 0 of ep0 and frame 0 of ep1 (still 0..119 permutation, now interleaved!).
    gi_arr[0], gi_arr[60] = gi_arr[60], gi_arr[0]
    it2 = it.set_column(it.schema.get_field_index("index"), "index", pa.array(gi_arr.tolist(), type=pa.int64()))
    pq.write_table(it2, ip)
    with pytest.raises(ValueError, match="interleaved"):
        validate_lerobot_v3_source(ds_interleaved)


def test_real_readonly_manifests_metadata_and_recovery_gate() -> None:
    # Safe read-only verification against sanitized repo manifests (zero copied raw data).
    cm = load_clean100_manifest()
    sm = load_clean100_sha256_manifest()
    assert cm["total_episodes"] == EXPECTED_CLEAN100_EPISODES == 100
    assert cm["total_frames"] == EXPECTED_CLEAN100_FRAMES == 82527
    assert len(sm.get("files", sm)) == EXPECTED_CLEAN100_SHA256_FILES == 306
    ep_lens = [int(ep["steps_executed"]) for ep in cm["episode_provenance"]]
    starts = [0]
    for ln in ep_lens[:-1]:
        starts.append(starts[-1] + ln)
    ends = [s + ln for s, ln in zip(starts, ep_lens, strict=True)]
    assert compute_complete_episode_windows(starts, ends, drop_n_last_frames=29) == 79627
    assert compute_complete_episode_windows(starts, ends, drop_n_last_frames=7) == 81827
    assert sha256_file(REPO_ROOT / "manifests/clean100_sha256_manifest.json") == (
        "73a92981b7c1a3e047f0689e1cc613b5f6043783b150d43c72266560f48cf037"
    )

    # Pending recovery/DAgger stage: scoped future_dagger_precommit_24 ok, holdout blocked, strict trace validation.
    spec = RecoveryStageSpec(
        stage_id="diffusion_dagger_r1",
        base_task_id="cube_handover_v1",
        base_policy_type="diffusion",
        base_checkpoint_id="diffusion_028000_ema",
    )
    ok_plan = plan_recovery_round(spec, [998300, 998301])
    assert ok_plan["status"] == RECOVERY_STAGE_PENDING_STATUS
    assert ok_plan["seed_audit"]["ok"] is True and ok_plan["synthetic_labels_generated"] is False
    bad_plan = plan_recovery_round(spec, [5000, 9000])
    assert bad_plan["seed_audit"]["ok"] is False

    with pytest.raises(ValueError, match="non-empty"):
        validate_recovery_candidate_traces([])
    with pytest.raises(ValueError, match="allowlist"):
        validate_recovery_candidate_traces([{"label": "policy_failure_unverified", "accepted": True, "strict_passed": True, "relaxed_passed": True, "guard_failure": None}])
    with pytest.raises(ValueError, match="strict bool True"):
        validate_recovery_candidate_traces([{"label": "physically_recertified_recovery", "accepted": "true", "strict_passed": True, "relaxed_passed": True, "guard_failure": None}])
    assert validate_recovery_candidate_traces([{"label": "physically_recertified_recovery", "accepted": True, "strict_passed": True, "relaxed_passed": True, "guard_failure": None}])["ok"] is True
