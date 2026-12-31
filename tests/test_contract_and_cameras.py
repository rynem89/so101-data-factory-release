"""Contract, folded home pose, calibrated 3-camera rig, zero-offset, and asset tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from bimanual_so101.core.paths import (
    HEX_PRISM_USDA_PATH,
    HOME_POSE_PRESETS_JSON_PATH,
    resolve_robot_usd_path,
)
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    FOLDED_HOME_Q_6,
    FOLDED_HOME_UNFOLD_VIA_6,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_PHYSICS_HZ,
    build_contract_for_profile,
)


def test_hybrid_contract_and_folded_home_parity() -> None:
    c = build_contract_for_profile(ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
    c.validate()
    assert c.physics_hz == M16_PHYSICS_HZ == 60
    assert c.control_hz == M16_CONTROL_HZ == 20
    assert c.decimation == M16_DECIMATION == 3
    assert c.camera_rig.camera_order == M16_CAMERA_KEYS
    assert c.camera_rig.wrist_optical_shift_m == 0.0
    assert c.camera_rig.overview.preset_id == "legacy_overhead_v1"
    assert c.camera_rig.left_wrist.preset_id == "wide_bimanual_v1"
    assert c.camera_rig.right_wrist.preset_id == "wide_bimanual_v1"
    assert c.q_home_left_rad == FOLDED_HOME_Q_6 == c.q_home_right_rad

    home_json = json.loads(HOME_POSE_PRESETS_JSON_PATH.read_text(encoding="utf-8"))
    folded = home_json["home_pose_presets"]["folded_home_v1"]
    assert list(FOLDED_HOME_UNFOLD_VIA_6) == folded["unfold_via_rad"]
    assert c.unfold_via_rad == tuple(folded["unfold_via_rad"])

    intr = c.camera_rig.overview.intrinsics_3x3()
    assert math.isclose(intr[0, 0], 16.5 * 480.0 / 20.955, rel_tol=1e-9)
    assert math.isclose(intr[0, 2], 240.0, rel_tol=1e-9)


def test_production_rejects_nonzero_wrist_shift() -> None:
    with pytest.raises(ValueError, match="diagnostic_only=True"):
        build_contract_for_profile(
            ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
            diagnostic_only=False,
            diagnostic_wrist_shift_m=0.018,
        )
    diag = build_contract_for_profile(
        ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        diagnostic_only=True,
        diagnostic_wrist_shift_m=0.018,
    )
    assert diag.camera_rig.wrist_optical_shift_m == 0.018
    assert diag.camera_rig.diagnostic_only is True


def test_cluttered_room_dr_deterministic_and_non_red() -> None:
    from bimanual_so101.schedulegen.cluttered_room_dr import (
        sample_cluttered_room_dr,
        verify_layout_non_red_and_keepout,
    )

    a = sample_cluttered_room_dr(940000, (-0.34, -0.04), scene_profile="cluttered_room_v1")
    b = sample_cluttered_room_dr(940000, (-0.34, -0.04), scene_profile="cluttered_room_v1")
    assert a == b
    assert len(a["distractors"]) == 4
    assert verify_layout_non_red_and_keepout(a, (-0.34, -0.04))


def test_missing_robot_usd_fails_with_actionable_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SO101_ROBOT_USD_PATH", raising=False)
    with pytest.raises(FileNotFoundError, match="prepare_robot_assets.py"):
        resolve_robot_usd_path(tmp_path / "does_not_exist.usd", must_exist=True)


@pytest.mark.sim_deps
def test_hex_prism_usda_opens_if_pxr_available() -> None:
    Usd = pytest.importorskip("pxr.Usd")
    stage = Usd.Stage.Open(str(HEX_PRISM_USDA_PATH))
    assert stage is not None
    real_layers = [lyr for lyr in stage.GetUsedLayers() if not lyr.anonymous]
    assert len(real_layers) == 1
