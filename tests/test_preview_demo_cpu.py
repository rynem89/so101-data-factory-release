"""Use real user-owned recorded footage when an explicit fixture is provided."""
import os
from pathlib import Path
import importlib.util
import pytest
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("preview_demo", ROOT/"scripts/preview_demo.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def test_real_recorded_camera_preview():
    local = os.getenv("SO101_PREVIEW_DATASET")
    if not local:
        pytest.skip("optional actual user-owned dataset fixture")
    r = m.collect(dataset_dir=Path(local))
    assert len(r["cameras"]) == 3 and r["no_physics_or_motion"]
    body = m.make_html(r)
    assert body.count("<video ") == 3 and "No live simulator" in body
    assert "http://" not in body and "https://" not in body and body.count("file:") == 3
    assert all(v["sha256"] and int(v["nb_read_frames"]) > 0 for v in r["cameras"].values())

def test_real_diagnostic_not_dataset():
    local = os.getenv("SO101_PREVIEW_DIAGNOSTIC")
    if not local:
        pytest.skip("optional actual user-owned visual-only fixture")
    r = m.collect(video_dir=Path(local))
    assert r["source_kind"] == "diagnostic_video" and "not dataset or certification" in m.make_html(r)
    assert len({v["nb_read_frames"] for v in r["cameras"].values()}) == 1

def test_reject_source_scope():
    with pytest.raises(ValueError): m.collect()
    with pytest.raises(ValueError): m.collect(dataset_dir="x", video_dir="y")
    with pytest.raises(ValueError): m.collect(dataset_dir="x", clip=-1)
