"""Read-only parser and scanner for canonical SO-101 closed-loop evaluation receipts.

Supports:
  1. ``benchmark_result_v1`` (``results/*.json`` shipped with the repository)
  2. Native closed-loop ``eval_seeds_summary.json`` / ``eval_40seeds_summary.json``
  3. VLA evaluation ``receipt.json`` files (with per-seed ``results[]``)
  4. Reference ``evaluation_locked40`` evidence summaries
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .pathjail import DataRoot, walk_limited

CHUNK_BUDGET_MS = 400.0
MEDIA_SUFFIXES: tuple[str, ...] = (".mp4", ".m4v", ".webm", ".gif", ".png", ".jpg", ".jpeg")

# Strict allowlist mapping bundled champion checkpoint_ids to their exact asset filenames.
# Historical / non-champion runs NEVER inherit another checkpoint's videos.
_BUNDLED_CHAMPION_VIDEO_PREFIXES: dict[str, tuple[str, ...]] = {
    "cosmos3_edge_r32_036k_ema": ("cosmos36k_",),
    "diffusion_028000_ema": ("diffusion_",),
    "smolvla_032000_ema": ("smolvla_",),
    "xvla_v5_12k_ema": ("xvla_",),
    "act_adaptive_v2_d1792000_u018667_ema": ("act_",),
}

_FAMILY_ALIASES: tuple[tuple[str, str], ...] = (
    ("cosmos", "cosmos3_edge"),
    ("diffusion", "diffusion"),
    ("smolvla", "smolvla"),
    ("xvla", "xvla"),
    ("act", "act"),
)

_SEED_RE = re.compile(r"seed[_-]?(\d{3,7})", re.IGNORECASE)


@dataclass
class MetricSplit:
    passed: int = 0
    total: int = 40
    nominal: int = 0
    random: int = 0

    @property
    def rate_pct(self) -> float:
        return round(100.0 * self.passed / self.total, 1) if self.total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total": self.total,
            "nominal": self.nominal,
            "random": self.random,
            "rate_pct": self.rate_pct,
        }


@dataclass
class EvalRun:
    id: str
    label: str
    policy_family: str
    checkpoint_id: str
    split: str
    total_episodes: int
    is_locked40: bool
    rw_retreat: MetricSplit
    rw_basket: MetricSplit
    strict1050: MetricSplit
    strict900: MetricSplit
    stages: dict[str, int] = field(default_factory=dict)
    strict_stages: dict[str, int] = field(default_factory=dict)
    guards: dict[str, int] = field(default_factory=dict)
    strict_failures: dict[str, int] = field(default_factory=dict)
    latency_ms: dict[str, Any] = field(default_factory=dict)
    smoothness: dict[str, Any] = field(default_factory=dict)
    peak_vram_mib: float | None = None
    eval_peak_vram_mib: float | None = None
    policy_server_vram_mib: float | None = None
    train_pytorch_mem_gb: float | None = None
    train_total_gpu_mib: float | None = None
    exposure_draws: int | None = None
    exposure_passes: float | None = None
    execution_horizon: int | None = None
    n_obs_steps: int | None = None
    status: str = "verified"
    source_file: str = ""
    source_root_id: str = ""
    seeds: list[dict[str, Any]] = field(default_factory=list)
    videos: list[dict[str, Any]] = field(default_factory=list)
    training_recipe: dict[str, Any] | None = None
    is_champion: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rw_retreat"] = self.rw_retreat.to_dict()
        d["rw_basket"] = self.rw_basket.to_dict()
        d["strict1050"] = self.strict1050.to_dict()
        d["strict900"] = self.strict900.to_dict()
        return d


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-").lower() or "run"


def _infer_family(text: str) -> str:
    low = text.lower()
    for token, fam in _FAMILY_ALIASES:
        if token in low:
            return fam
    return "other"


def _format_latency(tel: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(tel, dict):
        return {}, {}
    budget = float(tel.get("chunk_budget_ms") or CHUNK_BUDGET_MS)
    scope = str(tel.get("scope") or "")
    cohort: str | None = None
    if "locked40" in scope:
        cohort = "locked40"
    elif any(tok in scope for tok in ("4_recorded", "4_shared", "4seed", "4_seed")):
        cohort = "4-seed"
    mean_ms = tel.get("mean_ms")
    p50_ms = tel.get("p50_ms")
    p95_ms = tel.get("p95_ms")
    # Extract 4-seed preview latency strictly separately; never mix preview p95 into locked40 p95.
    prev_obj = tel.get("preview_4seed") if isinstance(tel.get("preview_4seed"), dict) else {}
    prev_mean = prev_obj.get("mean_ms") if prev_obj.get("mean_ms") is not None else tel.get("preview_4seed_mean_ms")
    prev_p50 = prev_obj.get("p50_ms") if prev_obj.get("p50_ms") is not None else tel.get("preview_4seed_p50_ms")
    prev_p95 = prev_obj.get("p95_ms") if prev_obj.get("p95_ms") is not None else tel.get("preview_4seed_p95_ms")
    lat: dict[str, Any] = {
        "mean_ms": float(mean_ms) if mean_ms is not None else None,
        "p50_ms": float(p50_ms) if p50_ms is not None else None,
        "p95_ms": float(p95_ms) if p95_ms is not None else None,
        "cohort": cohort,
        "scope": scope or None,
        "preview_mean_ms": float(prev_mean) if prev_mean is not None else None,
        "preview_p50_ms": float(prev_p50) if prev_p50 is not None else None,
        "preview_p95_ms": float(prev_p95) if prev_p95 is not None else None,
        "chunk_budget_ms": budget,
        "rt_ratio_mean": round(float(mean_ms) / budget, 3) if mean_ms is not None and budget > 0 else None,
        "rt_ratio_p95": round(float(p95_ms) / budget, 3) if p95_ms is not None and budget > 0 else None,
        "realtime_ok": (float(mean_ms) <= budget) if mean_ms is not None else None,
        "precision": tel.get("precision"),
    }
    smooth: dict[str, Any] = {}
    if tel.get("acc_l2_mean") is not None:
        smooth["acc_l2_mean"] = float(tel["acc_l2_mean"])
    if tel.get("jerk_l2_mean") is not None:
        smooth["jerk_l2_mean"] = float(tel["jerk_l2_mean"])
    if tel.get("boundary_to_within_ratio") is not None:
        smooth["boundary_to_within_ratio"] = float(tel["boundary_to_within_ratio"])
    return lat, smooth


def _metric_from_dict(raw: Any, total: int) -> MetricSplit:
    if isinstance(raw, dict):
        return MetricSplit(
            passed=int(raw.get("passed", 0)),
            total=int(raw.get("total", total)),
            nominal=int(raw.get("nominal", 0)),
            random=int(raw.get("random", 0)),
        )
    return MetricSplit(passed=0, total=total)


def _discover_videos(videos_roots: list[DataRoot]) -> list[dict[str, Any]]:
    discovered: list[dict[str, Any]] = []
    for root in videos_roots:
        if not root.path.is_dir():
            continue
        for dirpath, filenames in walk_limited(root.path, max_depth=4):
            for fname in filenames:
                fp = dirpath / fname
                if fp.suffix.lower() not in MEDIA_SUFFIXES:
                    continue
                rel = fp.relative_to(root.path).as_posix()
                seed_m = _SEED_RE.search(fname)
                discovered.append(
                    {
                        "root_id": root.id,
                        "path": rel,
                        "name": fname,
                        "kind": "video" if fp.suffix.lower() in (".mp4", ".m4v", ".webm") else "image",
                        "family_hint": _infer_family(rel),
                        "seed": int(seed_m.group(1)) if seed_m else None,
                        "is_rand": "rand" in fname.lower() or "rnd" in fname.lower(),
                        "url": f"/api/media?root={root.id}&path={rel}",
                    }
                )
    return discovered


def _match_videos(run: EvalRun, all_videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    run_seeds = {int(s["seed"]) for s in run.seeds if s.get("seed") is not None}
    explicit_paths = {str(s["video_path"]) for s in run.seeds if s.get("video_path")}
    champ_prefixes = _BUNDLED_CHAMPION_VIDEO_PREFIXES.get(run.checkpoint_id, ())
    is_catalog_run = run.status == "verified" and Path(run.source_file).name.endswith("_verified.json")
    run_dir = Path(run.source_file).parent.as_posix()
    for v in all_videos:
        name_low = v["name"].lower()
        basename = Path(v["path"]).name
        v_rel = str(v["path"])
        matched = False
        if any(ep == v_rel or ep.endswith("/" + basename) or ep == basename for ep in explicit_paths):
            matched = True
        elif champ_prefixes and any(name_low.startswith(pfx) for pfx in champ_prefixes):
            matched = True
        elif (
            not is_catalog_run
            and v["family_hint"] == "other"
            and v["seed"] is not None
            and v["seed"] in run_seeds
            and (run_dir in ("", ".") or v_rel.startswith(run_dir + "/") or v["root_id"] != run.source_root_id)
        ):
            matched = True
        if matched:
            matches.append(v)
    # Show MP4 videos first, then GIF previews, sorted by seed.
    matches.sort(key=lambda x: (0 if x["kind"] == "video" else 1, x["seed"] or 999999, x["name"]))
    return matches


def _normalize_per_seed_list(raw_rows: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_rows, list):
        return []
    out: list[dict[str, Any]] = []
    for r in raw_rows:
        if not isinstance(r, dict) or "seed" not in r:
            continue
        rw_st = r.get("rw_stages") or {}
        st_st = r.get("strict_stages") or {}
        rwr = bool(r["rw_retreat"]) if "rw_retreat" in r else bool(r.get("real_world_passed") and r.get("retreat_bonus"))
        rwb = bool(r["rw_basket"]) if "rw_basket" in r else (bool(r["real_world_passed"]) if "real_world_passed" in r else rwr)
        st_ok = bool(r["strict1050"]) if "strict1050" in r else bool(r.get("strict_passed"))
        entry = {
            "seed": int(r["seed"]),
            "randomized": bool(r.get("randomized")),
            "rw_basket": rwb,
            "rw_retreat": rwr,
            "strict1050": st_ok,
            "pickup": bool(r["pickup"]) if "pickup" in r else bool(rw_st.get("pickup") or st_st.get("pickup")),
            "handover": bool(r["handover"]) if "handover" in r else bool(rw_st.get("handover") or st_st.get("handover")),
            "steps": int(r.get("steps") or r.get("rw_control_steps") or r.get("control_steps") or 0),
            "reason": str(r.get("reason") or r.get("rw_reason") or r.get("strict_failure") or r.get("guard_failure") or ""),
        }
        if r.get("video_path"):
            entry["video_path"] = str(r["video_path"])
        out.append(entry)
    out.sort(key=lambda x: (1 if x["randomized"] else 0, x["seed"]))
    return out


def _parse_studio_record_v1(doc: dict[str, Any], rel_path: str, root: DataRoot) -> list[EvalRun]:
    total = int(doc.get("total_episodes", len(doc.get("per_seed") or [])))
    split = str(doc.get("split") or ("locked40" if total == 40 else f"dev{total}"))
    fam = str(doc.get("policy_family") or _infer_family(rel_path))
    cid = str(doc.get("checkpoint_id") or Path(rel_path).parent.name or "run")
    lat_raw = doc.get("latency_ms") or {}
    lat, smooth = _format_latency(
        {
            **lat_raw,
            **(doc.get("smoothness") or {}),
            "chunk_budget_ms": lat_raw.get("chunk_budget_ms") or CHUNK_BUDGET_MS,
        }
        if lat_raw
        else None
    )
    return [
        EvalRun(
            id=_slug(f"studio-{fam}-{cid}-{total}"),
            label=str(doc.get("label") or cid),
            policy_family=fam,
            checkpoint_id=cid,
            split=split,
            total_episodes=total,
            is_locked40=bool(doc.get("is_locked40", split == "locked40" and total == 40)),
            rw_retreat=_metric_from_dict(doc.get("rw_retreat"), total),
            rw_basket=_metric_from_dict(doc.get("rw_basket"), total),
            strict1050=_metric_from_dict(doc.get("strict1050"), total),
            strict900=_metric_from_dict(doc.get("strict900"), total),
            stages={str(k): int(v) for k, v in (doc.get("rw_stages") or {}).items()},
            latency_ms=lat,
            smoothness=smooth or dict(doc.get("smoothness") or {}),
            peak_vram_mib=float(doc["eval_peak_vram_mib"]) if doc.get("eval_peak_vram_mib") is not None else (float(doc["peak_total_vram_mib"]) if doc.get("peak_total_vram_mib") is not None else None),
            eval_peak_vram_mib=float(doc["eval_peak_vram_mib"]) if doc.get("eval_peak_vram_mib") is not None else (float(doc["peak_total_vram_mib"]) if doc.get("peak_total_vram_mib") is not None else None),
            policy_server_vram_mib=float(doc["policy_server_vram_mib"]) if doc.get("policy_server_vram_mib") is not None else None,
            train_pytorch_mem_gb=float(doc["train_pytorch_mem_gb"]) if doc.get("train_pytorch_mem_gb") is not None else None,
            train_total_gpu_mib=float(doc["train_total_gpu_mib"]) if doc.get("train_total_gpu_mib") is not None else None,
            status="verified" if (split == "locked40" and total == 40) else split,
            source_file=rel_path,
            source_root_id=root.id,
            seeds=_normalize_per_seed_list(doc.get("per_seed")),
            training_recipe=dict(doc["training_recipe"]) if isinstance(doc.get("training_recipe"), dict) else None,
        )
    ]


def _parse_benchmark_result_v1(doc: dict[str, Any], rel_path: str, root: DataRoot) -> list[EvalRun]:
    runs: list[EvalRun] = []
    fam = str(doc.get("policy_family") or _infer_family(doc.get("record_id", "")))
    status = str(doc.get("status") or "verified")
    model = doc.get("model") or {}
    training = doc.get("training") or {}
    evaluation = doc.get("evaluation") or {}

    if status != "verified":
        return runs

    sample_exp = training.get("sample_exposure_28k") or {}

    for row in evaluation.get("locked40") or []:
        cid = str(row.get("checkpoint_id") or doc.get("record_id") or "ckpt")
        total = int(row.get("total_episodes", 40))
        tel_raw = row.get("policy_telemetry")
        lat, smooth = _format_latency(tel_raw)
        # Strict VRAM separation: NEVER substitute training VRAM into eval peak_vram_mib!
        eval_vram = row.get("eval_peak_vram_mib")
        if eval_vram is None:
            eval_vram = row.get("peak_total_vram_mib")
        srv_vram = row.get("policy_server_vram_mib")
        if srv_vram is None and isinstance(row.get("training_recipe"), dict):
            srv_vram = row["training_recipe"].get("policy_server_vram_mib")
        tr_pt_gb = row.get("train_pytorch_mem_gb")
        if tr_pt_gb is None and isinstance(row.get("training_recipe"), dict):
            tr_pt_gb = row["training_recipe"].get("train_pytorch_mem_gb")
        tr_tot_mib = row.get("train_total_gpu_mib")
        if tr_tot_mib is None and isinstance(row.get("training_recipe"), dict):
            tr_tot_mib = row["training_recipe"].get("train_total_gpu_mib")
        draws = row.get("exposure_draws")
        passes = row.get("exposure_passes")
        if cid == "diffusion_028000_ema":
            draws = draws or sample_exp.get("sampled_eligible_anchors")
            passes = passes or (
                round(float(sample_exp["nominal_anchor_equivalent_epochs"]), 2)
                if sample_exp.get("nominal_anchor_equivalent_epochs") is not None
                else None
            )
        # Exact per-checkpoint recipe only — ZERO family/top-level fallback inheritance!
        own_recipe = dict(row["training_recipe"]) if isinstance(row.get("training_recipe"), dict) else None
        runs.append(
            EvalRun(
                id=_slug(f"{doc.get('record_id', fam)}-{cid}"),
                label=str(row.get("label") or cid),
                policy_family=fam,
                checkpoint_id=cid,
                split="locked40" if total == 40 else f"custom{total}",
                total_episodes=total,
                is_locked40=(total == 40),
                rw_retreat=_metric_from_dict(row.get("rw_retreat"), total),
                rw_basket=_metric_from_dict(row.get("rw_basket"), total),
                strict1050=_metric_from_dict(row.get("strict1050"), total),
                strict900=_metric_from_dict(row.get("strict900"), total),
                stages={str(k): int(v) for k, v in (row.get("rw_stages") or {}).items()},
                strict_stages={str(k): int(v) for k, v in (row.get("strict_stages") or {}).items()},
                guards={str(k): int(v) for k, v in (row.get("rw_failures") or {}).items()},
                strict_failures={str(k): int(v) for k, v in (row.get("strict_failures") or {}).items()},
                latency_ms=lat,
                smoothness=smooth,
                peak_vram_mib=float(eval_vram) if eval_vram is not None else None,
                eval_peak_vram_mib=float(eval_vram) if eval_vram is not None else None,
                policy_server_vram_mib=float(srv_vram) if srv_vram is not None else None,
                train_pytorch_mem_gb=float(tr_pt_gb) if tr_pt_gb is not None else None,
                train_total_gpu_mib=float(tr_tot_mib) if tr_tot_mib is not None else None,
                exposure_draws=int(draws) if draws is not None else None,
                exposure_passes=round(float(passes), 2) if passes is not None else None,
                execution_horizon=row.get("execution_horizon") or model.get("execution_horizon"),
                n_obs_steps=row.get("n_obs_steps") or model.get("n_obs_steps"),
                status=status,
                source_file=rel_path,
                source_root_id=root.id,
                seeds=_normalize_per_seed_list(row.get("per_seed")),
                training_recipe=own_recipe,
            )
        )

    for row in evaluation.get("dev8") or []:
        did = str(row.get("id") or "dev8")
        total = int(row.get("total_episodes", 8))
        runs.append(
            EvalRun(
                id=_slug(f"{doc.get('record_id', fam)}-dev8-{did}"),
                label=f"{doc.get('display_name', fam)} dev8 {did}",
                policy_family=fam,
                checkpoint_id=f"dev8_{did}",
                split="dev8",
                total_episodes=total,
                is_locked40=False,
                rw_retreat=MetricSplit(passed=int(row.get("rw_retreat_passed", 0)), total=total),
                rw_basket=MetricSplit(passed=int(row.get("rw_basket_passed", 0)), total=total),
                strict1050=MetricSplit(passed=int(row.get("strict1050_passed", 0)), total=total),
                strict900=MetricSplit(passed=int(row.get("strict900_passed", 0)), total=total),
                execution_horizon=row.get("execution_horizon"),
                status="dev8",
                source_file=rel_path,
                source_root_id=root.id,
            )
        )
    return runs


def _parse_native_summary(doc: dict[str, Any], rel_path: str, root: DataRoot) -> list[EvalRun]:
    overall = doc.get("overall")
    if not isinstance(overall, dict):
        return []
    total = int(overall.get("episodes", 0))
    if total <= 0:
        return []
    nom = doc.get("val_nominal") or {}
    rnd = doc.get("val_random") or {}
    fam = _infer_family(rel_path)
    split = "locked40" if total == 40 else f"dev{total}"
    parent_name = Path(rel_path).parent.name or Path(rel_path).stem
    infer_ms = doc.get("infer_ms_mean")
    lat, smooth = _format_latency({"mean_ms": infer_ms, "chunk_budget_ms": CHUNK_BUDGET_MS} if infer_ms is not None else None)
    vram = doc.get("peak_total_vram_mib") or (doc.get("vram_guard") or {}).get("peak_total_vram_mib")

    seeds: list[dict[str, Any]] = []
    for s in doc.get("per_seed") or []:
        if not isinstance(s, dict):
            continue
        rw_st = s.get("rw_stages") or {}
        st_st = s.get("strict_stages") or {}
        rwb = bool(s.get("real_world_passed"))
        rwr = bool(s.get("real_world_passed") and s.get("retreat_bonus"))
        seeds.append(
            {
                "seed": s.get("seed"),
                "randomized": bool(s.get("randomized")),
                "rw_basket": rwb,
                "rw_retreat": rwr,
                "strict1050": bool(s.get("strict_passed")),
                "pickup": bool(rw_st.get("pickup") or st_st.get("pickup")),
                "handover": bool(rw_st.get("handover") or st_st.get("handover")),
                "steps": int(s.get("rw_control_steps") or s.get("control_steps") or 0),
                "reason": str(s.get("rw_reason") or s.get("strict_failure") or s.get("guard_failure") or ""),
            }
        )

    return [
        EvalRun(
            id=_slug(f"native-{parent_name}-{total}"),
            label=parent_name.replace("_", " "),
            policy_family=fam,
            checkpoint_id=parent_name,
            split=split,
            total_episodes=total,
            is_locked40=(total == 40),
            rw_retreat=MetricSplit(
                passed=int(overall.get("rw_retreat_bonus_success", overall.get("rw_success", 0))),
                total=total,
                nominal=int(nom.get("rw_retreat_bonus_success", nom.get("rw_success", 0))),
                random=int(rnd.get("rw_retreat_bonus_success", rnd.get("rw_success", 0))),
            ),
            rw_basket=MetricSplit(
                passed=int(overall.get("rw_success", 0)),
                total=total,
                nominal=int(nom.get("rw_success", 0)),
                random=int(rnd.get("rw_success", 0)),
            ),
            strict1050=MetricSplit(
                passed=int(overall.get("strict_1050_success", 0)),
                total=total,
                nominal=int(nom.get("strict_1050_success", 0)),
                random=int(rnd.get("strict_1050_success", 0))),
            strict900=MetricSplit(
                passed=int(overall.get("strict_900_crosscheck_success", 0)),
                total=total,
                nominal=int(nom.get("strict_900_crosscheck_success", 0)),
                random=int(rnd.get("strict_900_crosscheck_success", 0))),
            stages={str(k): int(v) for k, v in (overall.get("rw_stage_counts") or {}).items()},
            strict_stages={str(k): int(v) for k, v in (overall.get("strict_stage_counts") or {}).items()},
            guards={str(k): int(v) for k, v in (overall.get("rw_reason_counts") or {}).items()},
            strict_failures={str(k): int(v) for k, v in (overall.get("strict_failure_counts") or {}).items()},
            latency_ms=lat,
            smoothness=smooth,
            peak_vram_mib=float(vram) if vram is not None else None,
            execution_horizon=doc.get("execution_horizon"),
            n_obs_steps=doc.get("n_obs_steps"),
            status="verified" if total == 40 else split,
            source_file=rel_path,
            source_root_id=root.id,
            seeds=seeds,
        )
    ]


def _parse_receipt_results(doc: dict[str, Any], rel_path: str, root: DataRoot) -> list[EvalRun]:
    results = doc.get("results")
    if not isinstance(results, list) or not results:
        return []
    total = len(results)
    split = str(doc.get("split") or ("locked40" if total == 40 else f"dev{total}"))
    ckpt = Path(str(doc.get("checkpoint") or Path(rel_path).parent.name)).name or Path(rel_path).parent.name
    parent_name = Path(rel_path).parent.name or ckpt
    fam = _infer_family(f"{parent_name} {ckpt} {doc.get('hello', {}).get('policy_type', '')}")
    nom = [r for r in results if not r.get("randomized")]
    rnd = [r for r in results if r.get("randomized")]

    def _cnt(rows: list[dict[str, Any]], fn: Any) -> int:
        return sum(1 for r in rows if fn(r))

    rw_stages: dict[str, int] = {}
    st_stages: dict[str, int] = {}
    guards: dict[str, int] = {}
    st_fails: dict[str, int] = {}
    seeds: list[dict[str, Any]] = []
    for r in results:
        for k, v in (r.get("rw_stages") or {}).items():
            if v:
                rw_stages[str(k)] = rw_stages.get(str(k), 0) + 1
        for k, v in (r.get("strict_stages") or {}).items():
            if v:
                st_stages[str(k)] = st_stages.get(str(k), 0) + 1
        rwr_ok = bool(r.get("real_world_passed") and r.get("retreat_bonus"))
        st_ok = bool(r.get("strict_passed"))
        if not rwr_ok:
            key = str(r.get("rw_reason") or r.get("guard_failure") or "timeout")
            guards[key] = guards.get(key, 0) + 1
        if not st_ok:
            key = str(r.get("strict_failure") or r.get("guard_failure") or "timeout")
            st_fails[key] = st_fails.get(key, 0) + 1
        seeds.append(
            {
                "seed": r.get("seed"),
                "randomized": bool(r.get("randomized")),
                "rw_retreat": rwr_ok,
                "strict1050": st_ok,
                "reason": str(r.get("rw_reason") or r.get("strict_failure") or r.get("guard_failure") or ""),
            }
        )

    lat_raw: dict[str, Any] | None = None
    if doc.get("mean_latency_ms") is not None:
        lat_raw = {
            "mean_ms": doc.get("mean_latency_ms"),
            "p50_ms": doc.get("p50_latency_ms"),
            "chunk_budget_ms": CHUNK_BUDGET_MS,
        }
    lat, smooth = _format_latency(lat_raw)
    vram = (doc.get("vram_guard") or {}).get("peak_total_vram_mib")
    is_locked = (split == "locked40" and total == 40)

    return [
        EvalRun(
            id=_slug(f"rcpt-{parent_name}-{total}"),
            label=parent_name.replace("_", " "),
            policy_family=fam,
            checkpoint_id=ckpt,
            split=split,
            total_episodes=total,
            is_locked40=is_locked,
            rw_retreat=MetricSplit(
                passed=_cnt(results, lambda r: r.get("real_world_passed") and r.get("retreat_bonus")),
                total=total,
                nominal=_cnt(nom, lambda r: r.get("real_world_passed") and r.get("retreat_bonus")),
                random=_cnt(rnd, lambda r: r.get("real_world_passed") and r.get("retreat_bonus")),
            ),
            rw_basket=MetricSplit(
                passed=_cnt(results, lambda r: r.get("real_world_passed")),
                total=total,
                nominal=_cnt(nom, lambda r: r.get("real_world_passed")),
                random=_cnt(rnd, lambda r: r.get("real_world_passed")),
            ),
            strict1050=MetricSplit(
                passed=_cnt(results, lambda r: r.get("strict_passed")),
                total=total,
                nominal=_cnt(nom, lambda r: r.get("strict_passed")),
                random=_cnt(rnd, lambda r: r.get("strict_passed")),
            ),
            strict900=MetricSplit(
                passed=_cnt(results, lambda r: r.get("strict900_crosscheck_passed")),
                total=total,
                nominal=_cnt(nom, lambda r: r.get("strict900_crosscheck_passed")),
                random=_cnt(rnd, lambda r: r.get("strict900_crosscheck_passed")),
            ),
            stages=rw_stages,
            strict_stages=st_stages,
            guards=guards,
            strict_failures=st_fails,
            latency_ms=lat,
            smoothness=smooth,
            peak_vram_mib=float(vram) if vram is not None else None,
            execution_horizon=(doc.get("hello") or {}).get("execution_horizon"),
            status="verified" if is_locked else split,
            source_file=rel_path,
            source_root_id=root.id,
            seeds=seeds,
        )
    ]


def _parse_json_file(fp: Path, rel_path: str, root: DataRoot) -> list[EvalRun]:
    try:
        doc = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(doc, dict):
        return []
    if doc.get("schema_version") == "eval_studio_record_v1":
        return _parse_studio_record_v1(doc, rel_path, root)
    if doc.get("schema_version") == "benchmark_result_v1":
        return _parse_benchmark_result_v1(doc, rel_path, root)
    if "overall" in doc and isinstance(doc["overall"], dict) and "episodes" in doc["overall"]:
        return _parse_native_summary(doc, rel_path, root)
    if isinstance(doc.get("results"), list) and doc["results"] and isinstance(doc["results"][0], dict):
        if "real_world_passed" in doc["results"][0] or "strict_passed" in doc["results"][0]:
            return _parse_receipt_results(doc, rel_path, root)
    return []


def scan_sources(runs_roots: list[DataRoot], videos_roots: list[DataRoot]) -> tuple[list[EvalRun], list[dict[str, Any]]]:
    """Scan configured read-only roots and return normalized runs plus discovered media."""
    all_runs: list[EvalRun] = []
    seen_ids: set[str] = set()

    for root in runs_roots:
        if not root.path.is_dir():
            continue
        for dirpath, filenames in walk_limited(root.path, max_depth=4):
            for fname in filenames:
                if not fname.endswith(".json"):
                    continue
                fp = dirpath / fname
                rel = fp.relative_to(root.path).as_posix()
                for run in _parse_json_file(fp, rel, root):
                    rid = run.id
                    idx = 2
                    while rid in seen_ids:
                        rid = f"{run.id}-{idx}"
                        idx += 1
                    run.id = rid
                    seen_ids.add(rid)
                    all_runs.append(run)

    videos = _discover_videos(videos_roots)
    for run in all_runs:
        run.videos = _match_videos(run, videos)

    # Mark best passing locked40 run per policy_family as champion (Task Completion = RW1650 Basket primary).
    best_by_family: dict[str, EvalRun] = {}
    for run in all_runs:
        if not run.is_locked40 or run.rw_basket.passed <= 0:
            continue
        cur = best_by_family.get(run.policy_family)
        if cur is None or (run.rw_basket.passed, run.rw_retreat.passed, run.strict1050.passed) > (cur.rw_basket.passed, cur.rw_retreat.passed, cur.strict1050.passed):
            best_by_family[run.policy_family] = run
    for champ in best_by_family.values():
        champ.is_champion = True

    all_runs.sort(
        key=lambda r: (
            0 if r.is_locked40 else 1,
            -r.rw_basket.passed,
            -r.rw_retreat.passed,
            -r.strict1050.passed,
            r.checkpoint_id.lower(),
            r.label.lower(),
        )
    )
    return all_runs, videos
