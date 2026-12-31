"""Pure-CPU helper for optional ``--record-videos`` retention and Eval Studio v3.1 provenance export."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VIDEO_RECORD_MODES: tuple[str, ...] = ("none", "failed", "passed", "all")
STUDIO_RECORD_FILENAME = "eval_studio_record.json"


def should_retain_seed_video(mode: str, *, rw_retreat_passed: bool, strict_passed: bool = False) -> bool:
    """Return True if a rollout video should be retained under ``mode``."""
    del strict_passed
    if mode not in VIDEO_RECORD_MODES:
        raise ValueError(f"Invalid --record-videos mode {mode!r}; expected {VIDEO_RECORD_MODES}")
    if mode == "none":
        return False
    if mode == "all":
        return True
    if mode == "passed":
        return bool(rw_retreat_passed)
    return not bool(rw_retreat_passed)


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def extract_checkpoint_training_recipe(checkpoint_dir: Path | None, *, policy_type: str) -> dict[str, Any]:
    """Best-effort extraction of training metadata from checkpoint config files (never fails)."""
    recipe: dict[str, Any] = {
        "policy_type": policy_type,
        "architecture": policy_type,
        "base_model": "Not recorded",
        "precision": "Not recorded",
        "effective_batch": "Not recorded",
        "optimizer_updates": None,
        "key_factors": [],
        "what_breaks": [],
    }
    if checkpoint_dir is None:
        return recipe
    cdir = Path(checkpoint_dir)
    for base in (cdir, cdir / "pretrained_model", cdir / "pretrained_model_ema"):
        cfg = _safe_load_json(base / "config.json")
        if cfg:
            recipe["architecture"] = str(cfg.get("type") or recipe["architecture"])
            if cfg.get("pretrained_path"):
                recipe["base_model"] = str(cfg["pretrained_path"])
            if cfg.get("chunk_size") is not None:
                recipe["chunk_size"] = cfg["chunk_size"]
            if cfg.get("n_action_steps") is not None:
                recipe["n_action_steps"] = cfg["n_action_steps"]
            if cfg.get("n_obs_steps") is not None:
                recipe["n_obs_steps"] = cfg["n_obs_steps"]
        tcfg = _safe_load_json(base / "train_config.json")
        if tcfg:
            if tcfg.get("steps") is not None:
                recipe["optimizer_updates"] = tcfg["steps"]
            bs = tcfg.get("batch_size")
            acc = ((tcfg.get("accelerator") or {}).get("gradient_accumulation") or {}).get("steps", 1)
            if bs is not None:
                recipe["effective_batch"] = f"{bs} x {acc} = {int(bs) * int(acc)}"
            mp = (tcfg.get("accelerator") or {}).get("mixed_precision")
            if mp:
                recipe["precision"] = str(mp)
        acfg = _safe_load_json(base / "adapter_config.json")
        if acfg and acfg.get("r") is not None:
            recipe["lora"] = f"r={acfg['r']}, alpha={acfg.get('lora_alpha')}"
    return recipe


def write_eval_studio_record(
    output_dir: Path,
    *,
    policy_type: str,
    split: str,
    checkpoint_dir: Path | None,
    per_seed: list[dict[str, Any]],
    record_videos: str = "none",
    video_paths: dict[int, str] | None = None,
    latency_ms: dict[str, Any] | None = None,
    smoothness: dict[str, Any] | None = None,
    peak_vram_mib: float | None = None,
    training_recipe: dict[str, Any] | None = None,
    label: str | None = None,
) -> Path:
    """Atomically write ``eval_studio_record.json`` ready for Eval Studio v3.1."""
    if record_videos not in VIDEO_RECORD_MODES:
        raise ValueError(f"Invalid record_videos mode: {record_videos!r}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(per_seed)
    nom = [r for r in per_seed if not r.get("randomized")]
    rnd = [r for r in per_seed if r.get("randomized")]
    vmap = dict(video_paths or {})

    enriched_seeds: list[dict[str, Any]] = []
    for row in per_seed:
        seed_id = int(row["seed"])
        rec = {
            "seed": seed_id,
            "randomized": bool(row.get("randomized")),
            "rw_retreat": bool(row.get("rw_retreat")),
            "strict1050": bool(row.get("strict1050")),
            "pickup": bool(row.get("pickup", False)),
            "handover": bool(row.get("handover", False)),
            "steps": int(row.get("steps", 0)),
            "reason": str(row.get("reason", "")),
        }
        if seed_id in vmap:
            rec["video_path"] = vmap[seed_id]
        enriched_seeds.append(rec)

    def _cnt(rows: list[dict[str, Any]], key: str) -> int:
        return sum(1 for r in rows if r.get(key))

    ckpt_name = Path(checkpoint_dir).name if checkpoint_dir is not None else policy_type
    payload = {
        "schema_version": "eval_studio_record_v1",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy_family": policy_type,
        "checkpoint_id": ckpt_name,
        "label": label or f"{policy_type} ({ckpt_name})",
        "split": split,
        "total_episodes": total,
        "is_locked40": (split == "locked40" and total == 40),
        "record_videos": record_videos,
        "videos_dir": "videos",
        "rw_retreat": {
            "passed": _cnt(enriched_seeds, "rw_retreat"),
            "total": total,
            "nominal": _cnt(nom, "rw_retreat"),
            "random": _cnt(rnd, "rw_retreat"),
        },
        "rw_basket": {
            "passed": _cnt(enriched_seeds, "rw_retreat"),
            "total": total,
            "nominal": _cnt(nom, "rw_retreat"),
            "random": _cnt(rnd, "rw_retreat"),
        },
        "strict1050": {
            "passed": _cnt(enriched_seeds, "strict1050"),
            "total": total,
            "nominal": _cnt(nom, "strict1050"),
            "random": _cnt(rnd, "strict1050"),
        },
        "strict900": {
            "passed": 0,
            "total": total,
            "nominal": 0,
            "random": 0,
        },
        "rw_stages": {
            "pickup": _cnt(enriched_seeds, "pickup"),
            "handover": _cnt(enriched_seeds, "handover"),
            "retreat_bonus": _cnt(enriched_seeds, "rw_retreat"),
        },
        "latency_ms": latency_ms or {},
        "smoothness": smoothness or {},
        "peak_total_vram_mib": peak_vram_mib,
        "training_recipe": training_recipe or extract_checkpoint_training_recipe(checkpoint_dir, policy_type=policy_type),
        "per_seed": enriched_seeds,
    }
    dest = out_dir / STUDIO_RECORD_FILENAME
    tmp = out_dir / f".{STUDIO_RECORD_FILENAME}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest
