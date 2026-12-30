"""Clean100 manifests, seed-split disjointness, and 36D causal observation leakage checks."""

from __future__ import annotations

import numpy as np

from bimanual_so101.data.clean100_manifest import (
    EXPECTED_CLEAN100_EPISODES,
    EXPECTED_CLEAN100_FRAMES,
    EXPECTED_CLEAN100_SHA256_FILES,
    check_state_36d_causality_arrays,
    load_clean100_manifest,
    load_clean100_sha256_manifest,
    verify_seed_splits_disjoint,
)


def test_clean100_manifest_exact_seeds_and_counts() -> None:
    m = load_clean100_manifest()
    assert m["total_episodes"] == EXPECTED_CLEAN100_EPISODES == 100
    assert m["total_frames"] == EXPECTED_CLEAN100_FRAMES == 82_527
    seeds = sorted(int(e["seed"]) for e in m["episode_provenance"])
    expected = list(range(940000, 940080)) + list(range(940100, 940120))
    assert seeds == expected
    assert all(int(e["dart_applied_ticks"]) == 0 for e in m["episode_provenance"])

    sha_m = load_clean100_sha256_manifest()
    assert len(sha_m) == EXPECTED_CLEAN100_SHA256_FILES == 306


def test_all_seed_splits_are_pairwise_disjoint() -> None:
    res = verify_seed_splits_disjoint()
    assert res["disjoint"] is True
    assert res["pool_counts"]["clean100_train"] == 100
    assert res["pool_counts"]["val_nominal_20"] == 20
    assert res["pool_counts"]["val_random_20"] == 20
    assert res["pool_counts"]["final_unseen_holdout_nominal_100"] == 100
    assert res["pool_counts"]["final_unseen_holdout_random_100"] == 100


def test_state_36d_causality_checker_detects_leak_and_accepts_causal_prev_cmd() -> None:
    rng = np.random.default_rng(7)
    s12 = rng.normal(0.0, 0.2, size=(20, 12))
    qd = rng.normal(0.0, 0.1, size=(20, 12))
    a12 = np.cumsum(rng.normal(0.0, 0.01, size=(20, 12)), axis=0)
    ep = np.zeros(20, dtype=np.int64)

    # Leaky (old clean100 exporter bug): current-tick action[t] in [24:36]
    s36_leaky = np.concatenate([s12, qd, a12], axis=1)
    r_leak = check_state_36d_causality_arrays(states_12=s12, states_36=s36_leaky, actions_12=a12, episode_indices=ep)
    assert r_leak["same_tick_leak_detected"] is True
    assert r_leak["causal_prev_action_verified"] is False

    # Fixed causal exporter: prev_cmd_{t-1} initialized to s12[0]
    prev_cmd = np.vstack([s12[:1], a12[:-1]])
    s36_causal = np.concatenate([s12, qd, prev_cmd], axis=1)
    r_ok = check_state_36d_causality_arrays(states_12=s12, states_36=s36_causal, actions_12=a12, episode_indices=ep)
    assert r_ok["same_tick_leak_detected"] is False
    assert r_ok["causal_prev_action_verified"] is True
