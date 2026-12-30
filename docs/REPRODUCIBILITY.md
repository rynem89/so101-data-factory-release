# Frozen reference and reproducibility

This record identifies the three learned-policy reference checkpoints and corpus. It is a **simulation benchmark**, not physical-robot evaluation or a public artifact release. New factory-generated data and models use their own immutable checksums and are separate experiments.

## Environment and data

- Two stock SO-101 arms, tabletop parallel, folded home, 60 Hz physics and 20 Hz control. Isaac Lab 3.1.0 + Newton 1.9.0, OVPhysX, OVRTX. Qualified profile `m16_hybrid_legacy_overhead_v1`, three actual native 480×480 RGB sensors: overview position [0, −0.05, 0.9] m, focal length 16.5 mm, wrist wide-v1 8 mm. The generic optional camera presets and desktop GUI are not reference policy input.
- Original 100 certified normal episodes / 82,527 controls, seed ranges 940000–940079 and 940100–940119. Original private payload SHA-256 manifest `73a92981b7c1a3e047f0689e1cc613b5f6043783b150d43c72266560f48cf037`; causal12 derivative exact manifest `cd84ef06026b45afba90b22b80e85dde5924d9f0de1792b6d1e7852d57d372ad`. The derivative retains q12/actions/three RGB videos, excludes the auxiliary 36D observation. The current causal36 factory export is validated separately. In the visual audit, 54 decoded frames sampled across Clean100 episodes 0/50/99 and current handover/stack/sort policy-camera outputs showed no off-table parking pad in the sampled RGB; this is a sampled visual check, not a whole-dataset claim. [Data format](DATA_AND_CLEAN100.md).
- ACT and Diffusion use RGB + measured q12 only, no task text. Cosmos uses the precise additional instruction: “Pick up the red cube with the left arm and hand it over in mid-air to the right arm. Return the left arm to its home pose while the right arm moves the red cube above the basket. Place the red cube in the basket by releasing it, then return the right arm to its home pose. Leave all other objects undisturbed.” Prompt UTF-8 SHA-256 `5ee9de4aefe50a3f608e40c91f0d24c0f903e49821121114b6aba035435c451f`. This replaces the shorter dataset task text at the model input only.
- LeRobot 0.7.1; model-specific configuration and native processors preserved. ResNet18 official checkpoint SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`; Cosmos base revision, native modules, tokenizer and adapter interface are recorded in [its exact config](../configs/cosmos_rank32_clean100.json). No pretrained base included.

## Reference outcomes and exposure

**Strict1050:** pickup, lift, mid-air handover, clean basket placement and both arms home for 3 s by 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. Strict900 uses the same requirements by 45 s. **Relaxed RW+retreat:** full task by 82.5 s with 0.5 s stable basket settle and 3 s both arms home; slip logged, same physical safeguards. The 40 matched evaluation seeds are nominal5000–5019 and randomized5100–5119.

| Model and frozen checkpoint | Applied updates | Actual sampled anchors | Strict1050 | Strict900 | Relaxed RW+retreat |
|---|---:|---:|---:|---:|---:|
| ACT adaptive EMA, physical24/effective96 | 18,667 | 1,792,000 | 18/40 | 17/40 | 20/40 |
| Diffusion EMA 28K, batch64 | 28,000 | 1,791,391 | 28/40 | 25/40 | 28/40 |
| Cosmos3-Edge rank32 EMA, physical4/effective8 | 32,000 | 255,997 | 28/40 | 27/40 | 29/40 |

Different objectives/pretraining and exposure. ACT was selected on independent dev8; Diffusion 28K and Cosmos 32K are retrospective on the previously accessed 40 seeds. The untouched final holdout is retained separately. See [exact metrics](EVALUATION_AND_RESULTS.md) and [training settings](TRAINING_RECIPES.md).

## Exact immutable checkpoint and evaluation receipt SHA-256

| Checkpoint | Saved weights (EMA) | Actual evaluation receipt |
|---|---|---|
| ACT adaptive | `559441ef364e737d657caa19436fdd7531ebc3605e2ed61b00c7072c2ef9d21c` | `987e54a766df668a15667ffd6fa40773d8f562cfbe53f458fd30f509ec02480a` |
| Diffusion 28K | `bdd5f5b41679a3a8e9077b39a1a8606767febe9639803a3716e2009465c98a3b` | `825f96b8c99d2b4f23d41a3a2c633f28a803992aba41bf779577404d2fa213b5` |
| Cosmos rank32 32K adapter-only | `a1cdc515065745eee259d083af9bf548cd826540538be3e71821f222265c7641` | `ab71a61e75752afe3b4cf49f3bd11edda219e2f610371e0a5bc2757198d8e3ca` |

Machine-readable [ACT evidence](reference_evidence/act_adaptive_1792k_locked40_verified.json), [Diffusion evidence](../results/diffusion_clean100_verified.json), [Cosmos configuration](../configs/cosmos_rank32_clean100.json) and [seed pools](../manifests/seed_splits.json) are retained as exact records needed by source validation. They do not include raw trajectory footage or weights. The intended private review destinations are [causal12 dataset](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) and [Cosmos EMA adapter](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema); verify their actual revisions and payloads before use. ACT/Diffusion weights are held separately pending rights clearance; their recipes and task-success results remain available in source. Public distribution remains unapproved. No full comparison of independent untouched final test or actual hardware is claimed.
