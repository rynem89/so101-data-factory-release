# Update Procedure: Future ACT `clean100` & Diffusion DAgger Results

Use this procedure whenever a **verified, physically evaluated** ACT `clean100` checkpoint or Diffusion DAgger corrective checkpoint finishes `locked40` evaluation.

## Non-Negotiable Rules
1. **Never mutate `clean100`:** Corrective/DAgger episodes live in a separate versioned directory with independent SHA-256 manifests.
2. **Never leak `locked40` or `final_unseen_holdout`:** Do not extract DAgger states, images, random seeds, or hyperparameter tuning decisions from `5000..5019`, `5100..5119`, `9000..9099`, or `9100..9199`. Use disjoint development pools (e.g., `future_dagger_precommit_24`: `998300..998311`, `998400..998411`).
3. **Avoid known Diffusion fine-tuning pitfalls:**
   - Freeze or explicitly control ResNet18 BatchNorm running statistics (60 BN layers / 180 buffers drifted during the rolled-back 512-step off-center fine-tune, regressing `dev8` from `6/8` to `3/8` mix / `4/8` control).
   - Never label unsafe, guard-terminated, or partial recovery states as valid expert targets.
4. **Verify dataset causality before training:**
   ```bash
   python3 scripts/verify_dataset.py --dataset-dir <new_dataset>/lerobot_v3_dataset --require-causal-36d
   ```
5. **Measure standalone `B=1` latency separately** (warmup + timed single-chunk passes) if populating `latency.standalone_b1_chunk_ms`, and attach its receipt SHA-256 (required by `results_schema.py`).
6. **Keep `environment_domain = "simulation"`** and record **primary `RW1650` Basket-Placement Success**, **`RW1650+retreat` (Retreat-Inclusive)**, and **secondary `strict1050` / `strict900`**.

## Step-by-Step Result Insertion
1. Confirm the `locked40` evaluation completed with `exit 0`, zero infrastructure aborts, `factory_exact` `N=16`, `H=8`, `flow_seed=0`, and identical safety guards.
2. Update `results/act_clean100_verified.json` for an independently authorized subsequent ACT comparison (preserve the original selected locked40 outcome) or `results/diffusion_dagger_pending.json` with:
   - `"status": "verified"`
   - Exact `ema_model_sha256` / checkpoint SHA-256, `summary_sha256`, `eval_wall_s`, `total_wall_s`, `peak_total_vram_mib`
   - Complete `rw_retreat`, `rw_basket`, `strict1050`, `strict900` (`passed`, `nominal`, `random`), stage counts, and failure breakdowns
   - Paired transitions vs `diffusion_028000_ema`
   - `evidence_citations` with SHA-256 digests
3. Validate schema & cross-field invariants:
   ```bash
   python3 scripts/validate_results.py
   python3 scripts/validate_results.py --markdown
   CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src" python3 -m pytest -q tests/
   ```
4. Update the headline summary in `README.md` only if warranted, detailed breakdowns in `docs/EVALUATION_AND_RESULTS.md` and the evidence ledger; add an entry to `CHANGELOG.md`. Preserve the archived historical README unchanged.
