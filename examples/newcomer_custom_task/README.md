# Newcomer Custom-Task Expert Example (CPU-Only)

This standalone directory shows how to define and run a custom rigid SO-101 task and
scripted IK expert **without editing any core file in `src/bimanual_so101/`** and without
changing any built-in task status.

- **Task ID:** `left_cube_reposition_example_v0` (not in `TASK_REGISTRY`; `unqualified`)
- **Generator ID:** `newcomer_left_reposition_ik_v0`
- **Artifacts:** standard `so101_expert_plan_artifact_v2` JSON + NPZ (`stage1_handoff_supported=false`)
- **Safety checks reused from core:** seed-pool conflict guard, canonical adaptive pickup,
  full-approach fixed-finger margin (`>= 1.0 mm`), wrist-camera-to-cube clearance (`>= 12.5 mm`),
  gripper-table (`>= 9.1 mm`), camera-table (`>= 15.0 mm`), inter-arm (`>= 14.0 mm`),
  raw joint limits, per-tick rate limits, right-arm-parked check, and folded-home boundaries.

## Reproducible CPU Commands

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

# 1. Nominal CPU plan + export
python3 examples/newcomer_custom_task/cube_reposition_template.py \
  --config examples/newcomer_custom_task/cube_reposition_cpu.yaml \
  --out-dir /tmp/newcomer_plan_demo --json

# 2. Custom target XY override within bounded workspace
python3 examples/newcomer_custom_task/cube_reposition_template.py \
  --config examples/newcomer_custom_task/cube_reposition_cpu.yaml \
  --seed-base 1007901 --target-xy '[-0.044,-0.228]' --json

# 3. Negative probe: reserved seed pool MUST exit nonzero (4)
python3 examples/newcomer_custom_task/cube_reposition_template.py \
  --config examples/newcomer_custom_task/cube_reposition_cpu.yaml \
  --seed-base 5000 --json

# 4. Negative probe: out-of-workspace target MUST fail closed
python3 examples/newcomer_custom_task/cube_reposition_template.py \
  --config examples/newcomer_custom_task/cube_reposition_cpu.yaml \
  --target-xy '[0.50,0.50]' --json
```

## Promotion Checklist (Before Live GPU Certification)

See `docs/BUILD_YOUR_OWN.md` and `docs/GPU_RUNBOOKS_N1.md`:
1. Add a dedicated native scene builder entry in `src/bimanual_so101/sim/task_scene_builders.py`.
2. Add a strict 60 Hz physical evaluator in `src/bimanual_so101/factory/task_evaluators.py`.
3. Register the task/generator with `qualification.status="unqualified"`, wire `stage_bridge.py` and `profiles.py`, and add positive + negative CPU tests.
4. Run guarded `N=1` OVPhysX Stage 1 certification and Stage 2 rendering using explicit dual-asset flags and `--allow-unqualified-task`.
