"""Dispatcher tests for the unlocked 4-rigid-task scripts/factory.py beginner CLI."""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "scripts/factory.py"
S = importlib.util.spec_from_file_location("factory_beginner_cli", P)
m = importlib.util.module_from_spec(S)
S.loader.exec_module(m)


def cli(*a):
    return subprocess.run([sys.executable, "-B", str(P), *map(str, a)], capture_output=True, text=True)


def args(*a):
    return m.build_parser().parse_args(a)


def plan(*a):
    p = cli(*a)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_catalogue_and_describe():
    assert cli("list").returncode == 0
    assert set(m.TASKS) == {"handover", "stack", "sorting", "box"}
    d = json.loads(cli("describe", "--task", "sorting").stdout)
    assert d["native_id"] == "multicolor_cube_sort_v1" and "Green" in d["description"]


def test_clean_and_corrected_are_distinct(tmp_path):
    for k in m.CATEGORIES:
        d = plan("generate", "--category", k, "--count", "2", "--seed", "985100", "--out", tmp_path / k)
        assert d["check"][d["check"].index("--categories") + 1] == m.CATEGORIES[k]
        assert d["check"][d["check"].index("--mode") + 1] == "plan_only"
        assert d["execute"] is None and d["execute_blocker"]
        assert not (tmp_path / k).exists()


def test_expert_and_full_owner_delegation(tmp_path):
    o = tmp_path / "out"
    assets = tmp_path / "assets"
    assets.mkdir()
    a = args("expert", "--out", str(o), "--asset-root", str(assets), "--manifest-sha", "a" * 64)
    d = m.make_generation(a)
    assert d["execute"][d["execute"].index("--mode") + 1] == "full" and "--execute" in d["execute"]
    assert "stage1_cert" in d["outputs"][0] and "lerobot_v3_dataset" in d["outputs"][-2]


def test_fail_closed_corrective_and_unsafe_execute(tmp_path):
    # Corrective categories are handover-only.
    for task in ("stack", "sorting", "box"):
        p = cli("generate", "--task", task, "--category", "pickup", "--out", tmp_path / task)
        assert p.returncode == 4 and "handover-only" in p.stderr
    # --execute without --explicit-go fails closed.
    assert cli("generate", "--execute", "--out", tmp_path / "x").returncode == 4
    assert cli("generate", "--render", "--stage1-only", "--out", tmp_path / "y").returncode == 4
    # Unknown task fails closed.
    assert cli("list", "--bogus").returncode != 0


def test_python_preserves_venv_symlink(tmp_path):
    v = tmp_path / "bin"
    v.mkdir()
    p = v / "python"
    try:
        p.symlink_to(Path(sys.executable).resolve())
    except OSError:
        pytest.skip("Symlink creation requires elevated privilege or Developer Mode on Windows")
    d = plan("generate", "--python", p, "--out", tmp_path / "o")
    assert d["check"][0] == str(p) and d["check"][0] != str(p.resolve())


def test_act_diagnostic_and_qualified_selection(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    a = [
        "evaluate", "--model", "act", "--checkpoint", str(tmp_path / "ck"),
        "--lerobot-python", sys.executable, "--out", str(tmp_path / "o"),
        "--asset-root", str(assets), "--manifest-sha", "a" * 64,
    ]
    assert cli(*a, "--split", "locked40").returncode == 4
    d = plan(*a, "--split", "locked40", "--diagnostic")
    assert "--unselected-diagnostic" in d["execute"] and d["metrics"]["domain"].startswith("simulation")


def test_cosmos_exact_and_fresh_routes(tmp_path):
    a = ["train", "--model", "cosmos", "--dataset", str(tmp_path / "dataset"), "--hub-cache", str(tmp_path / "hub"), "--out", str(tmp_path / "o")]
    assert cli(*a).returncode == 4
    d = plan(*a, "--data-profile", "causal12")
    assert d["execute"] is None and d["check"][-1] == "plan"


def test_manifest_rejects_path_traversal_and_incomplete(tmp_path):
    root = tmp_path / "d"
    root.mkdir()
    f = root / "x"
    f.write_text("payload")
    h = tmp_path / "m.json"
    h.write_text(json.dumps({"../x": hashlib.sha256(f.read_bytes()).hexdigest()}))
    a = args("train", "--model", "act", "--dataset", str(root), "--manifest", str(h), "--manifest-sha", m.sha(h), "--backbone", str(f), "--out", str(tmp_path / "out"))
    with pytest.raises(m.Held):
        m.verified_manifest(a)
    h.write_text(json.dumps({"x": m.sha(f)}))
    a.manifest_sha = m.sha(h)
    with pytest.raises(m.Held):
        m.verified_manifest(a)


def test_export_requires_actual_owner(tmp_path):
    assert cli("export", "--source-run", tmp_path, "--out", tmp_path / "new").returncode == 4
    assert cli("expert", "--mode", "gui", "--source-run", tmp_path, "--out", tmp_path / "new").returncode == 4


def test_unlocked_four_task_view_without_bundle_sha(tmp_path):
    for task in ("handover", "stack", "sorting", "box"):
        for view in ("perspective", "overview", "left_wrist", "right_wrist"):
            d = plan("view", "--task", task, "--view", view, "--out", tmp_path / f"{task}_{view}")
            assert d["check"] is not None
            assert view in d["check"]


def test_box_source_plans_exact_native_routes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text("{}")
    assets = tmp_path / "assets"
    assets.mkdir()
    basic = ["--task", "box", "--box-source", source, "--robot-asset-root", assets, "--out", tmp_path / "new"]
    a = plan("view", *basic, "--view", "right_wrist")
    assert a["check"][2].endswith("preview_handled_box_source.py") and a["execute"] is not None
    a = plan("expert", *basic, "--code-sha", "a" * 64)
    assert a["check"][-1] == "--preflight" and a["execute"][2].endswith("run_handled_box_source.py")
    assert "--export-lerobot" in a["execute"]
    g = plan("generate", *basic, "--count", "10", "--seed", "1", "--render")
    assert g["execute"][g["execute"].index("--count") + 1] == "10" and "--export-lerobot" in g["execute"]
    assert cli("expert", *basic, "--mode", "gui").returncode == 4
    assert cli("view", "--task", "handover", "--box-source", source, "--out", tmp_path / "o").returncode == 4
    assert not (tmp_path / "new").exists()


def test_box_export_requires_owner_hash_and_cpu(tmp_path):
    capture = tmp_path / "capture"
    capture.mkdir()
    owner = capture.with_suffix(".owner.json")
    owner.write_text(json.dumps({"status": "pass", "code_sha256": "a" * 64, "capture_path": str(capture)}))
    args0 = ["export", "--task", "box", "--source-run", capture, "--out", tmp_path / "export"]
    assert cli(*args0, "--owner-sha", "a" * 64).returncode == 4
    d = plan(*args0, "--owner-sha", m.sha(owner))
    assert not d["execute_gpu"] and d["check"][2].endswith("check_handled_box_capture.py") and d["execute"][2].endswith("export_handled_box_source.py")


def test_custom_cosmos_fresh_uses_exact_native_manifest_and_receipt(tmp_path):
    parent = tmp_path / "dataset"
    parent.mkdir()
    ds = parent / "lerobot_v3_dataset"
    ds.mkdir()
    mf = parent / "sha256_manifest.json"
    mf.write_text("{}")
    (parent / "dataset_manifest.json").write_text(json.dumps({"task_id": "multicolor_cube_sort_v1"}))
    (parent / "stage2_causal_36d_receipt.json").write_text("{}")
    basic = [
        "train", "--task", "sorting", "--model", "cosmos", "--data-profile", "fresh",
        "--dataset", ds, "--manifest", mf, "--manifest-sha", m.sha(mf),
        "--hub-cache", tmp_path, "--updates", "1000", "--save-every-applied", "500", "--out", tmp_path / "out",
    ]
    d = plan(*basic)
    assert d["check"][2].endswith("train_cosmos_custom.py") and d["check"][-1] == "plan" and d["execute"] is None
    receipt = tmp_path / "cpu.json"
    d = plan(*basic, "--cpu-receipt", receipt)
    assert d["check"][-3:] == ["cpu-preflight", "--cpu-receipt", str(receipt)]
    assert cli(*basic, "--cpu-receipt", receipt, "--cpu-receipt-sha", "a" * 64).returncode == 4
    receipt.write_text("{}")
    d = plan(*basic, "--cpu-receipt", receipt, "--cpu-receipt-sha", m.sha(receipt))
    assert d["execute"][2].endswith("train_cosmos_custom.py") and "--explicit-go" in d["execute"]
    assert cli(*basic, "--vram-cap", "16000").returncode == 4
    (parent / "dataset_manifest.json").write_text(json.dumps({"task_id": "cube_handover_v1"}))
    assert cli(*basic).returncode == 4


def test_generic_verify_native_flag_selection(tmp_path):
    ds = tmp_path / "dataset"
    ds.mkdir()
    mf = tmp_path / "sha.json"
    mf.write_text("{}")
    base = ["export", "--format", "verify", "--dataset", ds, "--manifest", mf, "--manifest-sha", m.sha(mf)]
    d = plan(*base)
    assert "--factory-manifest" in d["check"] and "--require-causal-36d" in d["check"]
    d = plan(*base, "--causal12")
    assert "--sha256-manifest" in d["check"] and "--require-causal12-only" in d["check"]


def test_native_stage2_asset_manifest_sha_not_dataset_manifest(tmp_path, monkeypatch):
    r = tmp_path / "stage1_receipt.json"
    o = tmp_path / "owner.json"
    r.write_text(json.dumps({"provenance": {"job_spec": {"num_cert_envs": 1, "num_render_envs": 1, "cpu_workers": 1}}, "num_envs": 1}))
    o.write_text("{}")
    monkeypatch.setattr(m, "source_receipt", lambda a: (r, o, m.sha(r), "b" * 64))
    a = args("export", "--task", "handover", "--source-run", str(tmp_path), "--asset-root", str(tmp_path), "--manifest-sha", "a" * 64, "--out", str(tmp_path / "new"))
    q = m.make_export(a)
    assert q["check"][q["check"].index("--analytical-manifest-sha256") + 1] == "a" * 64 and "--stage1-receipt" in q["execute"]
    a.asset_root = None
    q2 = m.make_export(a)
    assert q2["execute"] is None and q2["execute_blocker"]
    a.execute = True
    with pytest.raises(m.Held):
        m.make_export(a)
