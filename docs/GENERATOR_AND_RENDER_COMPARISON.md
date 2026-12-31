# Primary-Source Generator & Rendering Comparison

> **NO UNMATCHED SPEED RANKINGS.** Published benchmarks below use different robots, GPUs, environments, camera stacks, acceptance criteria, and timing boundaries. Never rank them directly against our private reference measurements or against each other without identical `so101_generator_benchmark_v2` matching keys (`scripts/so101_factory.py compare-generators`).

## 1. Primary-Source Reference Systems

| System | Primary Citation | Core Mechanism | Published Context (NOT comparable) | Strength / Gap vs SO-101 Data Factory |
|---|---|---|---|---|
| **NVIDIA AutoData 0.2 (official ScheduleGen workflow)** | [AutoData 0.2 ScheduleGen docs](https://isaac-sim.github.io/AutoData/main/pages/workflows/schedulegen/index.html) | Official buffered CPU MILP async lockstep pipeline for multi-arm skill scheduling and simulation validation | — | Primary official competitor/reference architecture. Our standalone factory focuses on dual SO-101 physical certification, causal LeRobot v3.0 export, and strict receipt provenance; no unmatched speed claim vs AutoData 0.2. |
| **MimicGen / Isaac Lab Mimic** | Mandlekar et al., CoRL 2023 ([arXiv:2310.17596](https://arxiv.org/abs/2310.17596)); [Isaac Lab v3.1 Mimic](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/features/imitation-learning/teleop_imitation.html) | Transforms annotated human subtask segments onto new object poses in parallel sim | Franka cube-stack demonstration generation (see primary documentation) | **Inspired** object-centric subtask reuse (`mimic_se3_retarget_cpu_v1` CPU path). Gap: we lack Mimic's general annotated-HDF5 engine and 300-env scaling. |
| **SkillGen / SkillMimicGen** | Garrett et al., CoRL 2024 ([arXiv:2410.18907](https://arxiv.org/abs/2410.18907)); [Isaac Lab v3.1 SkillGen](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/features/imitation-learning/skillgen.html) | Adapts local contact-rich skills and stitches free-space transit via GPU **cuRobo** | Basic stacking and adaptive-bin demo generation (see primary documentation) | **Adopted** contact-skill vs free-space transit split. Gap: our CPU RRT-Connect + B-spline planner is portable and GPU-free, but slower per complex obstacle query than cuRobo (`skillgen_curobo_adapter` remains placeholder). |
| **Isaac Lab-Arena** | [IsaacLab-Arena](https://github.com/isaac-sim/IsaacLab-Arena); [arXiv:2511.04831](https://arxiv.org/abs/2511.04831) | Composable `Scene × Embodiment × Task` authoring with affordance interfaces and large-scale parallel eval | — | **Adopted** decoupled `EmbodimentSpec` / `SceneSpec` / `TaskSpec` and backend capability gating. Gap: we focus narrowly on dual SO-101 physical cert + causal LeRobot export rather than broad multi-robot affordances. |

**Historical own measurement separation (no fastest claim):** `mixed100` (`100` demos / `85,348` frames) is strictly separate from the `218/220` physical certification attempt denominator and the curated normal-only `clean100` corpus (`100` eps / `82,527` frames).

## 2. Bounded High-Return Optimizations (Implemented vs Blocked)

| Candidate | Status in `rc/dec30-public-release-v1` | Honest Scope / Evidence |
|---|---|---|
| **Quota-tight batching (`--quota-tight`)** | **Implemented (opt-in, CPU-verified)** | Stops surplus category attempts once per-category quota is met, reducing wasted Stage 1 rollout ticks. Live GPU speedup unmeasured. |
| **Stage 2 vectorized pose packing (`--vectorized-pose-pack`) & length-bucketed waves (`--pack-waves-by-length`)** | **Implemented (opt-in, bit-exact CPU parity)** | Pre-packs contiguous poses and reduces padded tail idle ticks while preserving published `episode_index` ordering. Live GPU speedup unmeasured. |
| **Async Stage 2 MP4 writer (`--encode-queue-depth`, `--ffmpeg-threads`)** | **Implemented (opt-in, CPU-verified)** | Overlaps `ffmpeg` H.264 encoding with frame capture with hardened error propagation on `close()`. |
| **Adaptive hardware ceiling sweeps (`scripts/autotune_ceilings.py`)** | **Implemented (CPU-verified + measured ACT training matrix)** | Empirically proved on RTX 5090 for ACT training (`fast_equiv` + `torchcodec` `24×4=96`: **`+28.3%` draws/s** over `eager`, `236.11 → 302.94 draws/s`, `24.7%` less reserved VRAM). Stage 1/2 `N`-ladder remains plan-only until live GPU sweep. |
| **Full-spectrum hardware scaling (`select-profile`, multi-GPU seed sharding)** | **Implemented (CPU-verified, 16 profiles)** | Supports 8–16 GiB entry, RTX 5090 32 GiB (`N=32/16`, `720×720`), 48 GiB Pro, 80+ GiB datacenter (`N=64/32`, `1024×1024`), and multi-GPU shards on the same Isaac Lab 3.1 / Newton stack without forced downgrade (`canonical_n16_32g` remains sole `gpu_qualified`). |
| **GPU cuRobo transit planner (`SkillGen`)** | **Blocked / placeholder** | External CUDA/cuRobo stack not bundled in this repo. |
| **`NewtonWarpRenderer` / `NewtonOptixRenderer`** | **Blocked / unqualified** | `NewtonOptixRenderer` lacks deformable surface support; `NewtonWarpRenderer` disables CUDA graphs on deformable `tri_count > 0`; OVRTX RTPT `480×480` remains the only GPU-qualified renderer here. |

## 3. Best Bounded Dec 30 Speed Test Protocol (No Renderer Swap!)

1. **Async ffmpeg queue parity sweep (`--encode-queue-depth 0` vs `2` vs `4`):** Replay the **identical certified Stage 1 tape** through Stage 2 (`ovrtx_pathtraced`, `3 × 480×480 @ 20 Hz`, `--ffmpeg-threads` fixed) with `--encode-queue-depth 0` (synchronous baseline), `2`, and `4`. Assert exact decoded `3×480×480` RGB, frame count, timestamps, and `q` parity across all three runs, and compare full wall time, peak VRAM, and accepted demos/min.
2. **Stage 1 refill gating:** Do **not** enable continuous Stage 1 refill until `N=1`, `N=4`, and `N=16` physical parity checks pass cleanly.
3. **Zero renderer swap on Dec 30:** Keep `ovrtx_pathtraced` fixed for qualification; evaluate alternative renderers only in a separate post-release study.
