# Read-only data quality report

The factory can inspect an already completed, locally accessible Stage 1 physical-certification run and Stage 2 export without any simulator, GPU, download or dataset edits. It reuses the existing strict source/owner, causal-36D and MP4 validators and verifies the dataset byte manifest before decoding. The report does **not** certify new physics, real hardware, or publication rights.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B scripts/so101_factory.py report \
  --stage1-receipt <source-stage1-receipt.json> \
  --stage1-owner <stage1-owner-receipt.json> \
  --stage2-dir <completed-stage2-owner-directory> \
  --out <fresh-report.json>
```

The output parent directory must already exist, and the report file must not exist or be inside either source run. `--robot-usd` may point to the locally available exact source USD. Hard3 historical source requires the same independent `--hard3-source-proof` and `--hard3-source-proof-sha256` as its Stage 2 admission. No alternate safe path is inferred when proof is missing. `--container-only` is a faster diagnostic; it always reports HOLD (exit 4) because decoded RGB integrity was not checked. Default performs one CPU thread's streaming decode and verifies every declared frame; no total video frames are buffered.

Report semantics:
- Exact attempted, strict/relaxed, accepted, rejected and exported counts are tied to the actual source ledger, including unsuccessful certification attempts. Stage0 counts are absent unless recorded separately; no inference from Stage1 successes.
- Reset strata include task category and signs of exported cube offset x/y/yaw where source metadata provides them. They describe only observed accepted layouts, not a target distribution coverage proof.
- Joint tracking is the **maximum per-joint absolute radian error** from command at step t to measured q at step t+1. Concurrency requires that each arm independently has a non-jaw measured joint moving faster than 0.05rad/s. This is our explicitly defined descriptive threshold, not the published ScheduleGen metric. Observed peak joint speed is not a hardware saturation claim; unqualified hardware velocity/acceleration limits remain unavailable, hence null.
- The video check verifies container sample count, dimensions and nominal cadence with no composition-time offset, then decodes every RGB24 frame on CPU. Black is mean RGB intensity <2; possible frozen stream is a run of bitwise identical decoded frames covering at least one second. Legitimate static task holds can trigger that diagnostic; inspect before deciding anything about the renderer. Any black/frozen diagnostic causes HOLD, not a retroactive physical certification failure.
- The full source-bound causal verifier compares exported 36D previous **applied** actions, including the reset held target at row zero, to native source tapes; it also recomputes numeric stats. Every manifested payload is rehashed. The known unmanifested `export_summary.json` is separately checked against the exact owner-bound manifest and hashed; unknown extra files fail.
- Separate worker and owner walls are reported. The sum of two historically completed owned stage times is not an inclusive wall from plan start to dataset, and does not include waiting, planning, human input, or report CPU time. Missing inclusive evidence is `null`; throughput is explicitly labeled as exported demos per summed owned-stage hour.

The metric design is inspired by NVIDIA [AutoData 0.2.0 metrics](https://isaac-sim.github.io/AutoData/main/pages/references/metrics.html) and its [release notes](https://isaac-sim.github.io/AutoData/main/pages/references/release_notes.html), but uses our existing joint-space and causal trace contracts. AutoData also reports additional source-dependent metrics such as workspace diversity, end-effector jerk and actual hardware-limit ratios; these are not asserted here. [SimScale's benchmark](https://github.com/ARISE-Initiative/simscale/blob/5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52/README.md) measures synchronized environment steps without recording or domain randomization on a different task, robot and camera resolution; do not compare that throughput with full certified and encoded demonstration yield.
