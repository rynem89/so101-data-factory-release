# Factory CLI Reference

`scripts/factory.py` is the unified entry point for all four rigid bimanual tasks (`handover`, `stack`, `sorting`, `box`). It delegates to the guarded native planners, simulator, exporter, and policy trainers without weakening any safety checks.

- **Default (no execution flag):** prints a JSON plan with both the CPU check command and the live execution command.
- **`--check`:** runs the CPU-only preflight check.
- **`--execute --explicit-go`:** runs the guarded command in the current terminal.

Set `SO101_ASSET_ROOT` (or pass `--asset-root`) to your local licensed dual SO-101 robot assets directory. When `camera_equipped/portable_manifest.json` is present under `--asset-root`, its SHA-256 is computed automatically unless `--manifest-sha` is explicitly passed. For `box`, `SO101_BOX_SOURCE` (or `<asset-root>/handled_box_source`) is discovered automatically when present.

## Tasks

| CLI `--task` | Native ID | What both arms do |
|---|---|---|
| `handover` | `cube_handover_v1` | Left picks red cube, hands mid-air to right, right places in basket, both return home. Supports clean + optional scripted corrective categories. |
| `stack` | `cooperative_stack_bimanual_v1` | Concurrent three-cube staging and stacking (Blue, Red, Green) with measured-boundary replanning. |
| `sorting` | `multicolor_cube_sort_v1` | Same-color sorting with Red/Blue direct and Green table-supported R→L relay. |
| `box` | `handled_loaded_box_source_v1` | Coupled lift and carry of an open handled box holding 20 loose hex nuts onto a shelf, staged release, and retreat. |

## Subcommands

### `list` and `describe`

```bash
python scripts/factory.py list
python scripts/factory.py describe --task stack
```

### `view`

Inspect the static native scene (zero physics steps) from any camera (`perspective`, `overview`, `left_wrist`, `right_wrist`) or play back a recorded 3-camera episode:

```bash
python scripts/factory.py view --task handover --view perspective --seed 991100 --python "$SIM_PY" --out outputs/v_ho --check
python scripts/factory.py view --task stack    --view overview    --seed 991050 --python "$SIM_PY" --out outputs/v_st --check
python scripts/factory.py view --task sorting  --view left_wrist  --seed random --python "$SIM_PY" --out outputs/v_so --check
python scripts/factory.py view --task box      --view right_wrist --seed 0      --python "$SIM_PY" --out outputs/v_bx --check

# Recorded 3-camera HTML playback
python scripts/factory.py view --task handover --mode recorded \
  --dataset outputs/handover_10/dataset/lerobot_v3_dataset --out outputs/preview.html --execute --explicit-go
```

### `expert`

Run a single physically certified episode and render its 3-camera preview videos (pass `--stage1-only` to skip rendering, or `--seed random` for a fresh random seed):

```bash
python scripts/factory.py expert --task handover --seed 985100 --python "$SIM_PY" --out outputs/ho_ep1 --check
python scripts/factory.py expert --task stack    --seed 991050 --python "$SIM_PY" --out outputs/st_ep1 --check
python scripts/factory.py expert --task sorting  --seed 996800 --python "$SIM_PY" --out outputs/so_ep1 --check
python scripts/factory.py expert --task box      --seed 0      --python "$SIM_PY" --out outputs/bx_ep1 --check
```

`--gui` (or `--mode gui`) is available for replaying an accepted single `handover` episode in a native window.

### `generate`

Generate randomized clean cohorts (default `--count 10`, headless). Scale `--workers` for parallel CPU planning and `--cert-envs` / `--render-envs` (1–16) after confirming VRAM headroom on your GPU.

```bash
python scripts/factory.py generate --task stack   --count 10 --workers 4 --seed 992000 --render --python "$SIM_PY" --out outputs/st_10 --check
python scripts/factory.py generate --task sorting --count 10 --workers 4 --seed 997300 --render --python "$SIM_PY" --out outputs/so_10 --check
python scripts/factory.py generate --task box     --count 10 --workers 1 --seed 1      --render --python "$SIM_PY" --out outputs/bx_10 --check
```

Corrective categories (`--category pickup|handover|dual`) are **handover-only** and fail closed for `stack`, `sorting`, and `box`.

### `export`

Convert accepted Stage 1 trajectories into LeRobot v3 (`--format lerobot`), verify schema/causality/hashes (`--format verify`), or export a Cosmos training contract (`--format cosmos`):

```bash
python scripts/factory.py export --task handover --format lerobot --source-run outputs/ho_10 --python "$SIM_PY" --out outputs/ho_exp --check
python scripts/factory.py export --task box      --format lerobot --source-run outputs/bx_10 --python "$SIM_PY" --out outputs/bx_exp --check
python scripts/factory.py export --task sorting  --format verify  --source-run outputs/so_10 --check
```

### `train`

All four tasks support `--data-profile fresh` for `act`, `diffusion`, and `cosmos`. Use `--data-profile historical` or `causal12` strictly for the pinned `handover` Clean100 reference corpus.

```bash
python scripts/factory.py train --task handover --model act       --data-profile fresh --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MF" --manifest-sha "$SHA" --backbone "$RESNET" --out outputs/act --check
python scripts/factory.py train --task stack    --model diffusion --data-profile fresh --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MF" --manifest-sha "$SHA" --backbone "$RESNET" --out outputs/diff --check
python scripts/factory.py train --task box      --model cosmos    --data-profile fresh --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MF" --manifest-sha "$SHA" --hub-cache "$HUB" --updates 1000 --save-every-applied 500 --out outputs/cosmos --check
```

### `evaluate`

Evaluate frozen checkpoints closed-loop on `handover` (`dev4`, `dev8`, or `locked40` = 20 nominal + 20 randomized):

```bash
# Diffusion locked40 (works directly with --checkpoint)
python scripts/factory.py evaluate --task handover --model diffusion --split locked40 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --checkpoint "$CKPT" --out outputs/eval_diff --check

# ACT locked40 requires --selection, --evidence-root, and --selection-sha (or --diagnostic)
python scripts/factory.py evaluate --task handover --model act --split locked40 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --checkpoint "$CKPT" \
  --selection "$SEL_JSON" --evidence-root "$EV_DIR" --selection-sha "$SEL_SHA" \
  --out outputs/eval_act --check

# Cosmos locked40: --check runs CPU plan; live --execute --explicit-go additionally requires
# --qualification, --qualification-sha, --approval, and --approval-sha
python scripts/factory.py evaluate --task handover --model cosmos --split locked40 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --checkpoint "$BUNDLE" \
  --dataset "$CLEAN100" --hub-cache "$HUB" --out outputs/eval_cosmos --check
```

See [Evaluation & Results](EVALUATION_AND_RESULTS.md) for wiring closed-loop evaluators on `stack`, `sorting`, `box`, or custom tasks.
