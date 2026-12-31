# Expert Trajectory Construction & ScheduleGen MILP Pipeline

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Build Your Own](BUILD_YOUR_OWN.md) · [Corrective Demonstrations](CORRECTIVE_DEMONSTRATIONS.md)

This benchmark uses a standalone pure-CPU **ScheduleGen** multi-arm skill-scheduling generator (`src/bimanual_so101/schedulegen/`) to synthesize dual SO-101 handover trajectories before physical certification in OVPhysX.

![ScheduleGen 4-Stage Pipeline](../assets/media/arch/schedulegen_pipeline.svg)

## How the Expert Works — Code Map

Every task uses a **pure-CPU planner** to propose smooth, collision-checked 12D joint trajectories, followed by **guarded 60 Hz OVPhysX physical certification** in Stage 1. No learned policy or teleoperation is involved.

| Layer | Exact Repository Module / Library | Responsibility |
|---|---|---|
| **Skill extraction** | `bimanual_so101.schedulegen.skill_extractor` | Loads compatible source parquet or built-in `build_canonical_synthetic_seeds()` into 6 object-relative `TypedSkillTemplate`s. |
| **5-DoF IK & frames** | `bimanual_so101.schedulegen.kinematics` (`numpy`) | Damped-least-squares IK (`solve_ik_5dof`), joint-limit clamping, and USD/ScheduleGen frame transforms. |
| **Motion planning** | `bimanual_so101.schedulegen.motion_planner` (`scipy.interpolate.{CubicSpline,PchipInterpolator}`) | Elevated clearance arcs, fallback seeded Bidirectional RRT-Connect, shortcutting, B-spline smoothing, and per-tick velocity caps. |
| **Multi-arm scheduling** | `bimanual_so101.schedulegen.milp_scheduler` (`scipy.optimize.milp`, HiGHS) | Conflict intervals + big-M MILP scheduling so left retreat overlaps right carry safely with zero inter-arm collisions. |
| **Task planners** | `bimanual_so101.factory.tasks.*`, `bimanual_so101.factory.handled_box.planner`, `bimanual_so101.data.multicolor_relay_runtime` | Task-specific geometry adaptation for `handover`, `stack`, `sorting` (supported table relay), and `box` (20-nut cavity jitter + IK retargeting). |
| **Physical certification** | `bimanual_so101.data.batched_factory`, `bimanual_so101.factory.handled_box.runtime` | Runs planned 20 Hz targets through 60 Hz OVPhysX with `3.35 Nm` torque, contact, clearance, retention, and drop guards. |
| **Export & integrity** | `bimanual_so101.schedulegen.{exporter,bridge}`, `bimanual_so101.data.lerobot_v3_exporter` | Validates CPU gates, writes LeRobot v3 Parquet + 3 synchronized MP4 streams + `sha256_manifest.json`. |

To build your own expert and custom task on top of these modules, see [Build Your Own](BUILD_YOUR_OWN.md) and [`examples/newcomer_custom_task/`](../examples/newcomer_custom_task/README.md).

## ScheduleGen: Multiplying Clean Demos Across Seeds

Given one seed skill library (or built-in canonical templates), ScheduleGen **copies and adapts** the phase-structured expert motion across any number of randomized seeds:
1. Samples fresh collision-free object poses, yaw angles, and distractors for each seed.
2. Retargets grasp, lift, handover, and place waypoints using `solve_ik_5dof` while keeping wrist cameras clear and respecting joint bounds.
3. Re-connects phases with smooth splines (or RRT-Connect fallback) and re-solves the HiGHS MILP schedule so dual-arm timing stays conflict-free.
4. Drops any CPU-rejected plan before GPU launch, then runs Stage 1 physics certification so only genuinely physically successful episodes are rendered and exported.

### Hardware Scaling Table (`factory.py generate` — Clean Demos)

*Configuration starting points only — not simulator FPS/throughput benchmarks. Always start with `--cert-envs 1 --render-envs 1`, verify VRAM and host RAM headroom, and scale up only after passing Stage 1/2 parity checks. Use **clean demos** (`--category normal`) by default for all 4 tasks.*

| GPU Class | VRAM | Recommended `--workers` | `--cert-envs` | `--render-envs` | Suggested `--vram-cap` | Status |
|---|---:|---:|---:|---:|---:|---|
| **RTX 3090** | 24 GB | 4–6 | 4–8 | 1–4 | `20480` | Candidate (qualify locally) |
| **RTX 4090** | 24 GB | 6–8 | 4–8 | 2–4 | `20480` | Candidate (qualify locally) |
| **RTX 5090** | 32 GB | 8 | 1–16 | 1–16 | `28672` | **Reference qualified** (`handover` `N=16`) |
| **A100 40–80 GB** | 40–80 GB | 8–12 | 8–32 | *(verify RTX)* | `36864`–`73728` | Candidate (check OVRTX driver support) |

See [Hardware & Performance](HARDWARE_AND_PERFORMANCE.md) and [Adaptive Hardware Ceilings](ADAPTIVE_HARDWARE_CEILINGS.md) for tuning notes. For handover-only recovery trajectories, see [Corrective Demonstrations](CORRECTIVE_DEMONSTRATIONS.md).

## Verified scripted reference and explicit denominator

The expert is **a geometry-informed ScheduleGen plan followed by actual physics certification**, not a learned visual policy operating from RGB-only observations. A CPU plan's success alone does not certify real physics. Both historical Stage 1 ledgers are from the same current hybrid environment and DART-off. Their physical attempts are distinct category/seed pairs; the exact receipt hashes and counts are in [manifests/expert_reference_evidence.json](../manifests/expert_reference_evidence.json).

**Expert acceptance, not a learned-policy score:** Stage 1 requires the strict task-success predicate (lift, handover, stable basket placement and 3 s home dwell; monitored in-jaw slip fails strict) **and** the relaxed basket-settled predicate (0.5 s, slip logged) with no evaluator/physical guard failure, within the recorded trajectory limits. This is separate from the fixed-policy dual-horizon RW+retreat comparison; not a matched locked40 benchmark.

| Source | CPU planned | Physical attempt | Accepted strict + relaxed, no guard | Normal attempted/accepted |
|---|---:|---:|---:|---:|
| First factory | 134 | 124 | 123 | 80/80 |
| Additional library factory | 98 | 96 | 95 | 48/48 |
| Combined | 232 | 220 | 218 (99.1%) | 128/128 |

The two physical rejections were handover-correction cases (one pre-step torque guard, one stable grasp slip); the 12 CPU-planned but not physically attempted cases are not silently counted as either success or failure in the physical denominator. The final 200-demo library curated accepted trajectories into 120 normal / 30 pickup-corrected / 25 handover-corrected / 25 dual-corrected. **Clean100 selected 100 physically accepted normal episodes (82,527 frames); all 100 cross-reference exact strict and relaxed successful, guard-free, DART-off Stage 1 entries.** These are selected training data, not an independent benchmark. Twenty normal library seeds were reserved separately. No source physical-attempt seed overlaps the original 40 policy benchmark seeds.

No matching **scripted** locked40 receipt is available (targeted evidence search found none). The separate native MDP2 V6 phase-aligned learned state BC achieved 39/40 on the same seed IDs (20/20 nominal, 19/20 random), strict1050 and RW1050 with retreat, using privileged simulator state and 32 source demonstration episodes. This is neither the scripted expert nor camera-based learned policy; its task/runtime and RW1050 horizon differ from the canonical visual RW1650 benchmark. Keep it out of the ACT/Diffusion comparison headline. It does not establish a scripted 40/40 upper bound.

### Planned separate matched expert benchmark (not yet run)

Freeze the exact canonical 5000–5019 nominal and 5100–5119 randomized scene specs from the visual evaluator, including exact cube pose, distractor geometry, robot asset, object framing and seeded planner settings. Generate one normal ScheduleGen plan per fixed scene, with the planner explicitly receiving the canonical scene rather than its usual training-workspace random sampler. Any CPU planning failure remains in the denominator; no reseeding, changing geometry, retries chosen after outcome, or borrowing recorded source actions. Replay valid plans from verified fresh home states through the same native 20Hz/60Hz guards and strict900/1050 plus RW1650/retreat metrics. Stop on guards, report per-seed planning failures, physics failures, stage flags and actual timing; an infrastructure failure is not a score. Label geometry-privileged scripted method separately, and never use these locked seeds to tune learned policies or training data. Current generator/Stage 1 CLI is a training-library factory, not a turnkey matched expert runner; this needs a separately reviewed explicit-scene adapter before any GPU launch.

## 4-Phase ScheduleGen Pipeline

1. **Skill Extraction (`skill_extractor.py`)**
   - Loads one explicit compatible local action parquet (`--source-parquets` generator / `--source-parquet` factory / `SO101_SEED_PARQUET`), or uses built-in canonical synthetic templates when no source is supplied (`build_canonical_synthetic_seeds()`).
   - Produces 6 object-relative `TypedSkillTemplate`s:
     `left_pickup_cube`, `left_lift_to_handover`, `right_handover_grasp`, `left_release_retreat`, `right_place_in_basket`, `right_retreat_home`.
2. **Scene Adaptation (`adapt_skills_to_scene`) & Motion Planning (`motion_planner.py`)**
   - Solves 5-DoF damped-least-squares IK (`kinematics.solve_ik_5dof`) adapting skills to randomized `(cube_x, cube_y, cube_yaw)` and sampled non-red distractors.
   - Connects phases via clamped `CubicSpline` / `PchipInterpolator` elevated clearance arcs, falling back to deterministic seeded Bidirectional RRT-Connect (`max_iters=1500`, `step=0.12 rad`) + 60-pass greedy shortcut + clamped B-spline smoothing.
   - Enforces per-tick pacing caps (transit `0.028`, approach `0.022`, contact `0.016`, gripper `0.032` rad/tick) strictly within hard `0.035 rad` arm / `0.040 rad` jaw limits.
3. **HiGHS MILP Scheduling (`milp_scheduler.py`)**
   - Computes elementary Hold/Move inter-arm conflict intervals (`10.5 mm` co-grasp / `14 mm` non-co-grasp clearance).
   - Solves a HiGHS MILP (`scipy.optimize.milp`, `time_limit=5.0 s`, `big_m=3600.0`) with big-M conflict disjunctions and precedence constraints to overlap left retreat with right basket transit safely.
4. **CPU Quality Gates (`exporter.py`, `bridge.py`)**
   - Rejects any plan violating: 0 conflict violations, inter-arm `>= 10.5 mm`, camera-cube `>= 12.5 mm`, gripper-table `>= 8.5 mm`, camera-table `>= 15.0 mm`, distractor `>= 5.0 mm` (carried `>= 10.0 mm`), `right_motion_start >= left_lift_start`, raw step deltas (`<= 0.035 / 0.040 rad`), or joint limits (`tol=5e-4 rad`).

## Step-by-Step Construction of the 5 Physical Task Phases

| Phase | Exact ScheduleGen Construction |
|---|---|
| **1. Left Pickup** | Folds cube yaw mod 90° into `[-45°, +45°]`, searches 4 symmetric jaw headings × 4 pitch profiles (`max_grasp_abs_j4_rad=0.85`, `+1.40 mm` open-side `+X_tcp` centering, `z_pre >= 0.058 m`, `z_grasp >= 0.025 m`, `z_lift >= 0.115 m`). Unfolds from `folded_home_v1` via `unfold_via_rad`, hovers overhead (`z >= 110 mm`, 5-tick dwell), shifts wide-open descent `+4.5 mm` along `+X_tcp`, dwells (`pregrasp=6`, `grasp_open=6`), closes jaw to `LEFT_GRASP_CLOSED_RAD = 0.3480 rad` (`grasp_lock=10`), lifts with `post_lift_hold_steps=62` (>= 3.0 s lift gate). Corrective categories (`cat2_pickup_corr`, `cat4_dual_corr`) prepend a `[miss, retract, recenter]` recovery maneuver (`22–32 mm` XY miss, `45–50 mm` vertical retract). |
| **2. Mid-Air Handover** | Nominal handover position `(0.03, 0.0, 0.18)` in ScheduleGen frame (`(0.0, -0.27, 0.18)` USD env-local). Donor transits via `_Q_H1_L_MID -> _Q_H1_L_HO` (6-tick settle dwell). Receiver stays parked until `t_R_dep[0] >= t_L_dep[i_grasp] + 1`, opens jaw in place (~28 ticks), unfolds via `unfold_via_rad`, approaches `_Q_H1_R_VIA -> _Q_H1_R_PRE -> _Q_H1_R_GRASP` (open, 5-tick dwell). Corrective categories (`cat3_handover_corr`, `cat4_dual_corr`) prepend twist-free lateral/axial recovery (`14–22 mm` lateral, `45–50 mm` backoff). Receiver closes to `RIGHT_PRELOAD_LOCK_RAD = 0.3770 rad` for a **42-tick (`2.1 s`) bilateral dual-support overlap**, then tightens to `RIGHT_GRASP_TIGHT_RAD = 0.3710 rad` for a **68-tick solo hold** (~61 solo ticks >= 3.0 s). |
| **3. Left Retreat (Concurrent)** | Once the 42-tick bilateral overlap completes, Left opens jaw to `0.7854 rad`, executes a 2-stage downward peel (`_Q_H1_L_DOWN -> _Q_H1_L_BACK`), and sweeps via `unfold_via_rad` back to `folded_home_v1` closing jaw to `0.0 rad`. The HiGHS MILP schedules Left retreat **concurrently** with Right's solo hold and basket carry. |
| **4. Placement & Release of Red Cube** | Right carries the cube via elevated via-point to `NOMINAL_BASKET_XY = (0.26, -0.34)` in ScheduleGen frame (`(0.34, -0.04)` USD env-local): `pre_basket` (dwell 4) → `basket_drop` closed `0.3710 rad` (dwell 3) → `basket_drop` open `0.7854 rad` (dwell 4) → `post_drop` open. |
| **5. Right Retreat & Dwell** | Right lifts through `q_lift_safe -> unfold_via_rad -> q_home_r` (open), closes jaw to `0.0 rad`, and dwells **62 ticks + 5 settle ticks** (exceeding the 180-tick @ 60 Hz = 3.0 s home-dwell gate within `3.0°`). |

> Note: In the historical v1 repository, a closed-loop reactive 60 Hz force-feedback expert (`Episode`) returned to zero-home (`q=0`) instead of `folded_home_v1`. The active qualified `clean100` factory uses the offline ScheduleGen pipeline above, verified end-to-end in OVPhysX.

## Local vs Remote Worker Support

- **Local CPU parallelization:** **SUPPORTED** via `concurrent.futures.ProcessPoolExecutor` (`--cpu-workers`, default `2` for safe CPU staging; production workstation runs used `8` workers).
- **Local GPU Stage 1 / Stage 2:** **SUPPORTED** via isolated child subprocesses guarded by `fcntl.flock` (`/tmp/so101_gpu_verify.lock`).
- **Remote distributed ScheduleGen / factory workers:** **NOT SUPPORTED** in this codebase (no SSH/Ray/Dask/Slurm/Celery/gRPC dispatch exists). Only policy inference evaluation uses TCP (`PolicyWire v1`, localhost by default).

## CLI Usage

```bash
# Pure-CPU dry-run check
python3 scripts/generate_schedulegen_demos.py --count-per-category 1 --cpu-workers 2 --dry-run

# Real pure-CPU MILP planning (synthetic fallback, max 2 workers)
python3 scripts/generate_schedulegen_demos.py --categories cat1_normal --count-per-category 2 --seed-base 980501 --cpu-workers 2 --workspace-mode coverage_20mm_15deg --save-dir outputs/sg_targets --output-json outputs/sg_plan.json
# Physical certification is separate; see BUILD_YOUR_OWN.md
```

[← Back to README](../README.md) · [Quickstart](QUICKSTART.md)
