"""Pure-CPU ScheduleGen MILP planning checks across all 4 categories (synthetic fallback)."""

from __future__ import annotations

import pytest

from bimanual_so101.schedulegen.bridge import (
    SCHEDULEGEN_CATEGORIES,
    ScheduleGenNewtonConfig,
    plan_real_schedulegen_cases_cpu,
    probe_source_expert_and_schedulegen,
)


def test_in_repo_schedulegen_probe_complete() -> None:
    probe = probe_source_expert_and_schedulegen()
    assert probe, "Probe returned empty mapping"
    assert all(probe.values()), f"Missing in-repo ScheduleGen/core modules: {probe}"


@pytest.mark.cpu_slow
def test_schedulegen_plans_all_four_categories_on_cpu() -> None:
    cfg = ScheduleGenNewtonConfig(
        categories=SCHEDULEGEN_CATEGORIES,
        category_counts={cat: 1 for cat in SCHEDULEGEN_CATEGORIES},
        seed_base=940000,
    )
    res = plan_real_schedulegen_cases_cpu(cfg)
    assert res["planner_available"] is True, f"ScheduleGen unavailable: {res}"
    assert res["ok"] is True, f"ScheduleGen CPU plan failed: {res}"
    assert res["planned_count"] == 4
    assert res["failed_count"] == 0
    for case in res["planned_cases"]:
        assert case["cpu_gates_passed"] is True
        assert case["scheduled_ticks"] > 0
        assert case["min_camera_table_clearance_mm"] >= 0.0
        assert case["min_inter_arm_clearance_mm"] > 0.0
