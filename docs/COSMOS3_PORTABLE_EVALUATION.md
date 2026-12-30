# Cosmos3-Edge standalone evaluation candidate (native no-motion gate passed)

This additional route avoids the owner-local evaluator/source dependency. It serves the
actual saved native WAM policy via the factory's loopback PolicyWire and its existing
guarded OVPhysX/OVRTX closed-loop evaluator. It is **not** an independent reproduction
of the historical rank32 32K score (28/40 strict, 29/40 relaxed with retreat).
CPU tests alone establish no native GPU result. Separately, an actual native RTX 5090
no-motion qualification passed all eight checks on 12 training anchors, with zero physical
actions (receipt SHA-256 `6b040697773a3f9804cf0f77250409ed4fa3bf43a51f4546f1051ecf25331395`).
The native anchor semantics match this source; the local operational owner used a 5,120 MiB
idle cap for attested desktop graphics rather than the source default 4,095 MiB.
The earlier local standalone development attempt completed every one of four episodes
(recorded 1/4 strict and relaxed-with-retreat, pickup/lift4, handover3, strict placement1),
but its in-process renderer allocation prevented the old idle-release finalization. Its
raw records remain **partial-only HOLD**, not a final owner PASS or locked40 score.
A new external-owner finalization method below checks GPU release only after the entire
owned evaluator and policy-server process group exits. CPU lifecycle tests support this
design, but this updated method has not run live. Do not rerun old episodes solely to
manufacture a final receipt. A future live evaluation requires a newly reviewed
no-motion receipt on the exact same current source; old source hashes are not silently
accepted. This is not a reproduction of historical locked40. Do not skip the gates below.

## Local prerequisites

Use the same pinned native LeRobot version/module files, model revisions and licenses
described in [rank32 recipe](COSMOS3_EDGE_RANK32.md), and the factory simulation
installation and independently licensed dual assets. Supply the saved adapter-only EMA
bundle with its 10 actual native files, not only adapter weights; no base weights are
included here. Source asset acquisition is separate. Acquire/store only legally allowed
assets; no credentials in source or receipts. Use the exact staged causal12 clean100
manifest; arbitrary or newly generated exports are not yet qualified for this particular
evaluation screen. No original private training dataset or external project source is needed.

The native backend uses measured 12D absolute joint radians and exactly three causal
480px RGB streams, the full fixed handover prompt, saved native normalization/tokenizer,
H16 native prediction/H8 execution, domain0, UniPC30, and deterministic derived per-lane
coupled WAM RNG (no injected action noise). The transport's auxiliary36 is ignored.
The new server's noise semantics are not asserted bitwise equal to the historical server.
No policy clipping or physical-guard changes. The four precommitted development seeds
are not the locked40 benchmark.

## Stage A: actual native no-motion screen

Set paths to your local independently installed runtimes, licensed pinned cache,
adapter-only EMA and exact causal12 export. A training-anchor plan uses real
source frames and H16 labels from 4 train episodes, home/pregrasp/end-home, 12 anchors.
It is a sanity check and does not reuse the old private reserved teacher set.
The corrected pregrasp definition `full_h8_open_plateau_v2` uses the eight
full-open source targets immediately before the first actual jaw departure,
not eight controls before crossing a lower closing threshold. The original
portable v1 screen returned HOLD: all four pregrasp windows contained two
closing targets, unlike the historical open-hold gate. This protocol correction
retains the same four episodes, same per-anchor seed derivation method, all
thresholds, all other anchors, and native model; it is not a threshold or
model change. The prior failed receipt is not superseded by CPU checks.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src"
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/qualify_cosmos_portable.py \
  --bundle "$EMA" --dataset "$CAUSAL12" --hub-cache "$HUB" \
  --out "$TEACHER" --mode plan > "$TEACHER_PLAN"
sha256sum "$TEACHER_PLAN"
# Only after actual plan review, licensed asset prerequisites, and explicit GPU approval:
CUDA_VISIBLE_DEVICES=0 "$TRAIN_PY" scripts/qualify_cosmos_portable.py \
  --bundle "$EMA" --dataset "$CAUSAL12" --hub-cache "$HUB" \
  --out "$TEACHER" --mode execute --approval "$TEACHER_PLAN" \
  --approval-sha "$TEACHER_PLAN_SHA" --explicit-go
```

The actual worker hashes the full pinned base and checks loaded adapter tensor
membership and bytes; uses native saved preprocess/postprocess; checks typed and raw
HELLO, single and serial B2 direct vs same-model TCP prediction ≤1e-6rad; then
computes all 12 measured no-motion predictions against the predeclared label thresholds.
The owned GPU guard has a 600-second wall cap, 28,672 MiB cap and <4096 MiB idle
admission, exclusive GPU lock, cleanup and post-idle verification. A failed/missing
receipt cannot authorize subsequent evaluation. A pass is not manipulation success.

## Stage B: exact fresh development simulation

Use the actual stage A receipt and SHA, local simulator interpreter and all four
licensed dual-asset arguments. Define `DEV_PLAN`, `DEV`, `PHYSICAL_USD`,
`ANALYTICAL_USD`, `ANALYTICAL_MANIFEST` and its verified SHA locally.

```bash
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/eval_cosmos_portable.py \
  --bundle "$EMA" --dataset "$CAUSAL12" --hub-cache "$HUB" \
  --lerobot-python "$TRAIN_PY" --qualification "$TEACHER/qualification.json" \
  --qualification-sha "$QUAL_SHA" --robot-usd-path "$PHYSICAL_USD" \
  --analytical-usd-path "$ANALYTICAL_USD" \
  --analytical-manifest-path "$ANALYTICAL_MANIFEST" \
  --analytical-manifest-sha256 "$ANALYTICAL_SHA" --out "$DEV" > "$DEV_PLAN"
sha256sum "$DEV_PLAN"
# Only after actual stage A PASS and independent review:
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/eval_cosmos_portable.py \
  --bundle "$EMA" --dataset "$CAUSAL12" --hub-cache "$HUB" \
  --lerobot-python "$TRAIN_PY" --qualification "$TEACHER/qualification.json" \
  --qualification-sha "$QUAL_SHA" --robot-usd-path "$PHYSICAL_USD" \
  --analytical-usd-path "$ANALYTICAL_USD" \
  --analytical-manifest-path "$ANALYTICAL_MANIFEST" \
  --analytical-manifest-sha256 "$ANALYTICAL_SHA" --out "$DEV" \
  --approval "$DEV_PLAN" --approval-sha "$DEV_PLAN_SHA" --execute --explicit-go
```

An actual no-motion receipt is reverified in a CPU-only native subprocess before
simulation. Evaluation uses existing exact N16 factory scene, four real lanes and
padding, strict900/1050 and relaxed1650 horizons, H8 and separate nominal/randomized
seeds. The outer owner holds the original exclusive GPU lock through exit of both the
evaluator and its server (same child process group), with a hard 900-second wall,
28,672 MiB total cap, 4,096 MiB idle threshold and host RAM admission16/hard6 GiB.
The child records a pending completion and keeps all existing physical guards.
Only the outer owner writes final `eval_seeds_summary.json` after actual child exit0,
process-group reaping, post-exit idle verification, exact four persisted rows and
matching qualified model/source/asset evidence. Otherwise the owner receipt is HOLD.
A separately reviewed machine-specific operational admission option is not included
in this portable default; do not relax the hard total cap or modify guards to launch.
A new cohort result is a development score, not the historical independently measured
locked40 score. Neither public release rights nor a fresh external GPU installation
is qualified by this source addition.
