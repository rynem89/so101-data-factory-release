# Eval Studio v3.1 — Read-Only Leaderboard, 40-Seed Video Inspector & Recipe Explorer

> [← Back to README](../README.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md) · [Training Recipes](TRAINING_RECIPES.md) · [Factory CLI](FACTORY_CLI.md)

**Eval Studio v3.1** (`src/bimanual_so101/studio/`) is a zero-Node.js, zero-external-dependency, strictly **read-only** web dashboard built right into the SO-101 Data Factory. Ships preloaded with **16** verified `locked40` benchmark records across **Cosmos3-Edge R32 (`36K`/`32K`/`40K`)**, **Diffusion H32**, **SmolVLA 32K/48K/16K**, **X-VLA v5 PowerEMA (`12K`/`16K`) + v4 (`3K`/`8K`)**, and **ACT Adaptive v2**. **13 of 16** records include full 40-seed outcome chips, and **6 of 16** champion/base records include exact per-checkpoint `training_recipe` provenance cards (the 10 historical checkpoints intentionally set `training_recipe: null` with zero fallback inheritance).

## Quick Launch

```bash
# Default: serves shipped results/ + assets/media/eval/ on localhost
PYTHONPATH=src python3 scripts/factory.py studio --host 127.0.0.1 --port 8420

# Inspect a fresh evaluation run with recorded failed-seed MP4s
PYTHONPATH=src python3 scripts/factory.py studio --runs-dir outputs/eval_run --videos-dir outputs/eval_run/videos --host 0.0.0.0 --port 8420

# Export a self-contained offline HTML report (no server started)
PYTHONPATH=src python3 scripts/factory.py studio --export-html outputs/eval_snapshot.html
```

Open **`http://127.0.0.1:8420`** in your browser. Zero GPU required (`CUDA_VISIBLE_DEVICES=""`).

## What's New in v3.1

- **Wide full-screen layout:** `width: min(96vw, 1760px)` with crisp typography optimized for 1440p/4K screens (responsive down to 1280px).
- **Large video player (`1.35fr | 1fr`):** Up to `780px` wide with `0.25× / 0.5× / 1×` playback speed and RFC 7233 HTTP Range seeking.
- **All 40 clickable per-seed chips:** Grouped cleanly under **Nominal (`5000–5019`)** and **Random (`5100–5119`)** with filters (**All 40 | Passed | Failed | Has Video**). Clicking any seed shows its exact outcome, stage reached, control steps, failure/guard reason, and automatically loads its MP4/GIF if saved (or displays a clear `--record-videos` capture hint).
- **Policy & Training Recipe Card:** Available via the **Recipe** button on every leaderboard row, inside the **Side-by-Side Compare** matrix (2–4 models), and inside the **Video & Seed Inspector** — showing base weights, trainable/total params, LoRA/EMA/precision/batch/updates/draws, verified train & eval VRAM, Key Factors, What Breaks, copyable `train` + `evaluate --record-videos failed` CLI commands, recipe doc link, and Hugging Face link.

## Recording Per-Seed Videos During Evaluation (`--record-videos`)

```bash
# Quick dev4 check saving MP4s ONLY for failing seeds into outputs/eval_run/videos/seed_<id>.mp4
python scripts/factory.py evaluate --task handover --model act --split dev4 \
  --checkpoint /path/to/ema_ckpt --lerobot-python "$TRAIN_PY" \
  --record-videos failed --out outputs/eval_run --check

# Official ACT locked40 evaluation additionally requires:
#   --selection <sel.json> --evidence-root <ev_dir> --selection-sha <sha256>
# (or pass --diagnostic for non-official diagnostic locked40 runs).
```

Supported modes: `none` (default, fastest), `failed`, `passed`, `all`. Every evaluation writes `eval_studio_record.json` (containing `per_seed`, saved video paths, policy latency, smoothness, and extracted `training_recipe` metadata) directly loadable by Eval Studio v3.1.

## Security Model

- **Strictly read-only (`GET` / `HEAD` only):** `POST`, `PUT`, `DELETE`, `PATCH`, and `OPTIONS` all return `405 Method Not Allowed`.
- **Path-jail defense:** Every static asset, subdirectory switch, and media stream passes `resolve_jailed(...)` (`os.path.realpath`), rejecting `..` traversal, NUL bytes, symlinks escaping configured roots, and disallowed suffixes with HTTP `403`.

[← Back to README](../README.md) · [Evaluation & Results](EVALUATION_AND_RESULTS.md)
