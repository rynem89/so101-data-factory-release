"""Standalone pure-CPU distractor vector-closure helper (NOT imported by live v4).

Mathematically separates:
- ``clean``: unexplained force within unchanged ``contact_bindings.py`` tolerance
  (``1e-4 + 1e-5 * covered_scale``).
- ``proven_distractor_contact``: raw 21-body closure failed ONLY because an uncovered
  distractor/park-pad normal force accounts for the unexplained 3D vector within the
  same unchanged closure tolerance (``1e-4 + 1e-5 * (covered_scale + dist_scale)``).
- ``telemetry_invalid``: raw closure failed AND measured distractor forces do NOT
  account for the unexplained 3D vector (zero, wrong direction, or partial force).

Strictly stronger than Project 1's blind ``"Uncovered/inconsistent contact force"``
string catch, without weakening ``bimanual_so101.core/contact_bindings.py`` tolerances.
Zero top-level ``isaaclab``, ``torch``, or ``warp`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

CLOSURE_ABS_TOL_N: float = 1e-4
CLOSURE_REL_TOL: float = 1e-5
DEFAULT_CONTACT_THRESHOLD_N: float = 0.05


def infer_scale_from_decode_forces_error(residual_n: float, tolerance_n: float) -> dict[str, float]:
    """Invert ``tolerance = 1e-4 + 1e-5 * scale`` from ``contact_bindings.decode_forces``."""
    res = float(residual_n)
    tol = float(tolerance_n)
    inferred_scale = (tol - CLOSURE_ABS_TOL_N) / CLOSURE_REL_TOL
    pct = (100.0 * res / inferred_scale) if inferred_scale > 0.0 else float("inf")
    return {
        "residual_n": res,
        "tolerance_n": tol,
        "inferred_scale_n": inferred_scale,
        "residual_pct_of_scale": pct,
    }


def verify_uncovered_force_against_distractors(
    *,
    binding_source: str,
    net_normal_force_w: Sequence[float] | np.ndarray,
    covered_partner_forces_w: Mapping[str, Sequence[float] | np.ndarray],
    distractor_forces_w: Mapping[str, Sequence[float] | np.ndarray],
    contact_threshold_n: float = DEFAULT_CONTACT_THRESHOLD_N,
) -> dict[str, Any]:
    """Test whether uncovered 3D contact force closes exactly against distractor normal forces."""
    net = np.asarray(net_normal_force_w, dtype=np.float64).reshape(3)

    covered_sum = np.zeros(3, dtype=np.float64)
    covered_scale = 0.0
    for vec_raw in covered_partner_forces_w.values():
        vec = np.asarray(vec_raw, dtype=np.float64).reshape(3)
        covered_sum += vec
        covered_scale += float(np.linalg.norm(vec))

    unexplained_w = net - covered_sum
    raw_residual_n = float(np.linalg.norm(unexplained_w))
    raw_tolerance_n = CLOSURE_ABS_TOL_N + CLOSURE_REL_TOL * covered_scale

    dist_sum = np.zeros(3, dtype=np.float64)
    dist_scale = 0.0
    nonzero_items: list[tuple[str, float]] = []
    threshold_hits: list[str] = []
    for name, vec_raw in distractor_forces_w.items():
        vec = np.asarray(vec_raw, dtype=np.float64).reshape(3)
        mag = float(np.linalg.norm(vec))
        dist_sum += vec
        dist_scale += mag
        if mag > 1e-6:
            nonzero_items.append((str(name), round(mag, 6)))
        if mag >= float(contact_threshold_n):
            threshold_hits.append(str(name))

    nonzero_items.sort(key=lambda kv: kv[1], reverse=True)
    nonzero_distractors = dict(nonzero_items)

    post_residual_n = float(np.linalg.norm(unexplained_w - dist_sum))
    post_tolerance_n = CLOSURE_ABS_TOL_N + CLOSURE_REL_TOL * (covered_scale + dist_scale)

    proven_distractor_contact = bool(
        raw_residual_n > raw_tolerance_n
        and dist_scale > 1e-6
        and post_residual_n <= post_tolerance_n
    )
    remains_telemetry_invalid = bool(raw_residual_n > raw_tolerance_n and not proven_distractor_contact)
    primary_distractor = nonzero_items[0][0] if proven_distractor_contact and nonzero_items else None

    if raw_residual_n <= raw_tolerance_n:
        classification = "clean"
    elif proven_distractor_contact:
        classification = "proven_distractor_contact"
    else:
        classification = "telemetry_invalid"

    return {
        "binding_source": str(binding_source),
        "classification": classification,
        "proven_distractor_contact": proven_distractor_contact,
        "remains_telemetry_invalid": remains_telemetry_invalid,
        "primary_distractor": primary_distractor,
        "raw_residual_n": round(raw_residual_n, 9),
        "raw_tolerance_n": round(raw_tolerance_n, 9),
        "covered_scale_n": round(covered_scale, 9),
        "unexplained_force_w": [round(float(v), 6) for v in unexplained_w],
        "distractor_sum_w": [round(float(v), 6) for v in dist_sum],
        "distractor_scale_n": round(dist_scale, 9),
        "post_distractor_residual_n": round(post_residual_n, 9),
        "post_distractor_tolerance_n": round(post_tolerance_n, 9),
        "nonzero_distractors_n": nonzero_distractors,
        "distractors_above_threshold": sorted(threshold_hits),
        "contact_threshold_n": float(contact_threshold_n),
    }


__all__ = [
    "CLOSURE_ABS_TOL_N",
    "CLOSURE_REL_TOL",
    "DEFAULT_CONTACT_THRESHOLD_N",
    "infer_scale_from_decode_forces_error",
    "verify_uncovered_force_against_distractors",
]
