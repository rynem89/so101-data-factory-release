# Cosmos3-Edge WAM rank32 — optional native training/evaluation

**CPU-qualified recipe integration; live candidate unqualified.** This factory includes an opt-in native training worker, exact-data export binding, and external native teacher/evaluator bridge. No model bytes, tokenizer, third-party source, reserved teacher frames, or licensed simulator assets are bundled. The exact historical 32K result is not newly reproduced here. The owner-local external native runtime is still required for live evaluation; it is not a standalone fresh-clone evaluator.

The intended [Cosmos rank32 EMA adapter review repository](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) is owner-private and separate from this source. It contains no upstream base weights under the approved scope; the upload/revision must be verified before use. Public redistribution is not yet approved.

## Primary sources and exact lineage

- [LeRobot's Cosmos3-Edge model card (winning base revision 35d07f7f5ebedc020125dd06e87eee47109276ed)](https://huggingface.co/lerobot/Cosmos3-Edge/tree/35d07f7f5ebedc020125dd06e87eee47109276ed), [NVIDIA upstream Cosmos3-Edge (tokenizer reference revision 09e9b1216e26fbd0e7e3e8472b0b5e5953335c81)](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81), [OpenMDW 1.1 terms](https://openmdw.ai/license/1-1/), [NVIDIA Cosmos framework](https://github.com/NVIDIA/cosmos-framework), [NVIDIA model reference](https://docs.nvidia.com/cosmos/latest/cosmos3/model_reference.html).
- **Actual historical implementation:** installed LeRobot 0.7.1 native cosmos3_edge, not the generic public Cosmos WAM/Diffusers API. Wheel install has no direct_url commit record; [recipe manifest](../configs/cosmos_rank32_clean100.json) pins actual installed native configuration, processor, model, trainer and sampler SHA-256s rather than inventing a source commit. It also pins actual base revision/weight SHA, small processor/tokenizer files, historical EMA+raw+full-state checkpoint inventory, and the currently inspected external Newton/stock server sources. Upstream base is 4.6B parameters according to its card. Model card newer examples are not evidence of matching native source or task performance.
- Acquire these assets directly from official providers under their actual terms. For example, owner-approved separate acquisition with current HF CLI: `hf download lerobot/Cosmos3-Edge --revision 35d07f7f5ebedc020125dd06e87eee47109276ed`; tokenizer files only from NVIDIA pinned revision as listed in the recipe, not a second entire model. The exact HF cache refs must resolve to the pinned revisions. Inspect the source license, retain attribution/notice, and do not upload access tokens or weights. OpenMDW applies to model artifacts/derivatives per its terms; adapter-only distribution does **not** independently clear rights, dataset content or NVIDIA simulator asset rights. Private source only; publication still HOLD.

## Exact historical winner

| Item | Actual recipe |
|---|---|
| Input | 480×480 RGB overview, left wrist, right wrist (this order); measured 12D state; source 20 Hz; native view_size=[256,256], WAM video canvas; one observation |
| Action | H16 absolute joint targets in radians, L6 then R6, H8 closed-loop execution, no relative action anchor |
| Language | Exact red-cube handover prompt SHA5ee9de4a… (full UTF-8 text in recipe). Historical source parquet uses shorter same-task prompt; native preprocess replaces only task text without rewriting data |
| Normalization | VISUAL identity, STATE/ACTION quantiles from actual saved native processor. Retain processor JSON/normalizer tensors/tokenizer; never substitute local guessed stats. Historical config lists unused legacy 36D/relative auxiliary columns; pinned native model consumes OBS_STATE and ACTION (12D), not the leaking 36D auxiliary. Native evaluation supplies measured 12D and no 36D. |
| Native model | Cosmos3-Edge WAM, domain0, state enabled, generation stream train only, frozen vision encoder, gradient checkpointing, SDPA, float32 policy + BF16 accelerator; fresh action modules initialized (load_action_modules=false on fresh, true saved); video/action loss weights10/10 |
| LoRA | rank32 alpha64, dropout0, 112 q/k/v/o generation projections, 224 low-rank tensors 12,845,056 params; full action2llm/llm2action/action_modality_embed five tensors 8,458,240 params. Total229 tensors/21,303,296 trainable params |
| Schedule | seed1000, B4×accum2, 64,000 microiterations / 32,000 actual AdamW updates, 500 applied linear warmup, 31,500 linear decay to zero; LoRA LR5e-4, action LR2.5e-4, wd0; PowerEMA sigma_rel0.1 one update per applied step |
| Dataset | Exact historical 100 certified normal episodes, 82,527 rows. Fixed-zero idle processor min_streak18, native sampler drops65 final anchors/episode rather than16, 76,027 eligible. Actual per-micro index receipts total255,997 draws (3 short native batches of3 rather than4), 3.3672 window-equivalent passes; no padding. |
| Eval | EMA, UniPC30 guidance1, native stock BF16, H16/H8, fixed exact 40 seeds, factory_exact N16, OVPhysX/OVRTX unchanged, native torque/contact/camera/retention guards. Client flow_seed0; historical stock server did not explicitly bind the same per-chunk noise, so no bitwise deterministic repeatability claim. |

**Strict vs relaxed (SIM):** strict1050 requires the full pickup→handover→clean basket placement→both-arms-home task (3 s each of verified lift/handover support), including 3 s resting-at-home dwell, within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. Strict900 uses the same criteria by 45 s. Relaxed **RW+retreat** allows the same task up to 82.5 s with logged slip (not an automatic failure) but still requires clean 0.5 s basket settle, 3 s simultaneous resting cube + both arms home, and all physical safeguards. RW Basket is a separate full basket pass without mandatory retreat. Same closed-loop rollout, strict frozen while RW can continue safely; no hardware claim.

The historical segmented training owner intervals summed 24,808 s (6 h 53 min 28 s; excludes between-leg review/eval). Actual later 32K locked40: strict1050 28/40, strict900 27/40, RW+retreat 29/40 (nominal17/random12), lift36/handover33, three torque stops, no distractor contacts. Exact EMA adapter SHA a1cdc515065745eee259d083af9bf548cd826540538be3e71821f222265c7641; summary ab71a61e75752afe3b4cf49f3bd11edda219e2f610371e0a5bc2757198d8e3ca. It was a retrospective evaluation; 28K was the preceding predeclared selection, so no untouched final-holdout claim. Native evaluation performance telemetry stays private; this is simulation only.

Same100 demos, **not exposure matched**: Cosmos actual 255,997 draws vs ACT actual1,792,000 draws and Diffusion nominal1,792,000 (historical actual1,791,391 due native tails); roughly 7× fewer sampled anchors, **not fewer optimizer updates** (Cosmos32K, ACT18,667, Diffusion28K). Different model objectives, eligible anchors, base pretraining and hardware instrumentation make generalized superiority claims inappropriate.

## Runbook — CPU first, explicit owner live approval

Use the separate already compatible Python 3.12 LeRobot environment and `PYTHONPATH="$PWD/src"`; see [pinned package list](../configs/requirements-lerobot.txt). The native module hashes and full source asset manifest are stricter than a version string. Set offline flags; no implicit downloads or tracking uploads.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src"
# DATA: exact staged causal12 derivative (default, available for public-compatible fresh adaptation); HUB: actual HF hub cache directory.
# For historical raw benchmark reproduction add --data-profile historical to every command.
# OUT, WAM, CPU_RECEIPT must be fresh paths (outside repository/data source).
python scripts/export_cosmos_training_contract.py --dataset "$DATA" --out "$WAM"
python scripts/train_cosmos.py --dataset "$DATA" --hub-cache "$HUB" --out "$OUT" --mode plan
python scripts/train_cosmos.py --dataset "$DATA" --hub-cache "$HUB" --out "$OUT" --mode cpu-preflight --cpu-receipt "$CPU_RECEIPT"
```

The rank32 export extends the existing generic (rank16 alpha32) WAM description with a distinct exact-data recipe manifest; the generic contract is not changed. Two explicit modes:
- `--data-profile causal12` (default): exact staged derivative, SHA-256 of its 306-entry payload manifest `cd84ef06026b45afba90b22b80e85dde5924d9f0de1792b6d1e7852d57d372ad`. This is a fresh adaptation candidate from public-compatible source data when owner authorizes publication. No private 36D auxiliary required. The actual preflight compares full manifest and requires absence of leaky observation in parquet/info/stats/contract. Its selected state12/action12 and all three image statistics dictionaries match the historical data exactly; 300 videos and 100 episode bounds are preserved. The stored auxiliary action.delta_norm_12 is not a model input/target.
- `--data-profile historical`: exact private legacy raw archive only, 306 original manifest hashes, retained solely for historical reproduction. Do not share the leaky 36D raw archive.
Both use the same task membership and expected255,997 draws. Causal12 differs in schema and payload/data hashes; no exact historical training identity or performance promise. Use an owner-authorized downloaded/staged folder of real regular files (HF cache symlink trees must be materialized and verified). For other factory exports run the generic WAM adapter to audit data, then independently qualify their task/prompt/sampler/stats and new recipe; this exact runner intentionally rejects unsupported datasets. It does not silently fall back to private data.

For the staged causal12 directory use the released dataset's sha256_manifest.json directly; no converter or optimizer leakage is needed. CPU preflight checks actual 306 data hashes, current installed native source signatures, pinned small cache bytes, actual native sampler sample stream, actual fixed-zero processor, and actual meta-model trainable scope — deliberately **not** inference or a large base weight rehash. The live worker rechecks every pinned base byte before model loading. Review the actual CPU result and new source seal independently before live launch. The visible owner enforces exclusive GPU lock, offline, 28,672 MiB total cap, idle <4095 MiB, host RAM24 admission/6 hard, retained child cleanup/idle release, finite wall no more than12h.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Candidate, do not launch until independent live readiness review.
python scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" --hub-cache "$HUB" --out "$OUT" --mode execute \
  --cpu-receipt "$CPU_RECEIPT" --cpu-receipt-sha "$CPU_SHA" --wall-s 28800 --explicit-go
```

Fresh continuous 32K applied candidate saves every4K applied; same native procedure and scheduler clock, but historical run used segmented native resume and is not a bitwise equivalence claim. This new wrapper has not run its training callback on GPU. Native saved full checkpoints keep raw/EMA adapters, config, processor stats, tokenizer and training_state (Adam/EMA/RNG/scheduler); each milestone writes exact inventory sidecar outside native checkpoint. Preserve full state for future exact resume; the new portable wrapper **does not implement cross-host/stage resume**. The old owner-local segmented chain is separately proven and remains unchanged. Do not use generic resume that silently changes LR/sampler or treat EMA as full-state checkpoint.

## Evaluation via the actual external native runtime (not the factory's ACT/Diffusion worker)

The bridge checks exact external native sources and stock server; these are owner-local separately maintained Newton/learned-manipulation dependencies with their own required assets and runtime. Standard native evaluation must be invoked using that external simulation interpreter (with both factory and native source dirs in PYTHONPATH) and exact native sibling policy-serving environment. The stock builder uses a historical owner-local serving interpreter path, so this is not a turnkey external public clone. A portable installation must independently qualify its own relocated runtime, native assets and serving path; no unreviewed monkeypatch.

For the actual historical checkpoint/teacher only, native dry run requires full exact checkpoint SHA set and historical no-motion teacher digest; locked40 reproduction is retrospective, not a new score. Fresh new candidate must first qualify actual no-motion 12 frozen native anchors using the pinned external worker, then evaluate only the separate four development seeds. No hidden simulator state or test targets at inference; all native guards remain.

```bash
# Historical plan/dry-run with actual owner-local external Newton runtime:
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/eval_cosmos.py --native-root "$NATIVE_ROOT" --stock-server "$STOCK_SERVER" \
  --checkpoint "$HISTORICAL_CKPT" --teacher-integrity "$HISTORICAL_TEACHER" \
  --out "$NEW_EVAL_DIR" --mode plan > "$PLAN"
# Optional actual native --mode native-dry-run with a different fresh output.
# Historical live requires exact independently reviewed plan SHA + --explicit-go;
# no fresh locked40 selection/tuning.

# Novel completed checkpoint no-motion qualification (training interpreter):
CUDA_VISIBLE_DEVICES="" python scripts/qualify_cosmos_checkpoint.py --native-root "$NATIVE_ROOT" --stock-server "$STOCK_SERVER" \
  --checkpoint "$NEW_CKPT" --training-owner "$TRAIN_OWNER" --out "$NEW_TEACHER_DIR" --mode plan > "$TEACHER_PLAN"
# After independent review and actual GPU release:
CUDA_VISIBLE_DEVICES=0 python scripts/qualify_cosmos_checkpoint.py --native-root "$NATIVE_ROOT" --stock-server "$STOCK_SERVER" \
  --checkpoint "$NEW_CKPT" --training-owner "$TRAIN_OWNER" --out "$NEW_TEACHER_DIR" --mode execute \
  --approval "$TEACHER_PLAN" --approval-sha "$TEACHER_SHA" --explicit-go
# Once actual teacher owner EXIT0, finite/bounds/native gate PASS, no action applied:
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/eval_cosmos.py --native-root "$NATIVE_ROOT" --stock-server "$STOCK_SERVER" \
  --checkpoint "$NEW_CKPT" --training-owner "$TRAIN_OWNER" --teacher-integrity "$NEW_TEACHER_DIR/qualification.json" \
  --out "$NEW_DEV4" --mode plan > "$DEV_PLAN"
# Execute requires independently reviewed exact plan SHA + explicit-go, not a different checkpoint.
```

Novel bridge is CPU-prepared and unqualified for live. It refuses failed/missing actual native teacher evidence, checkpoint changes or incorrect cohort. No motion or training claim until separately actually performed and measured. No public launch or data/model upload by these scripts.

## Historical evaluator and standalone portable candidate (live HOLD)

The training wrapper can use the separately installed, exact hash-pinned LeRobot Cosmos native implementation and an explicitly acquired model revision; it does not need the historical simulator source. The evaluation/teacher bridge above is **not** a publicly turnkey evaluator: the separately supplied native Newton revision and stock inference server, 12 independently bound teacher anchor files, and original evaluator guard modules are external dependencies. Set `STOCK_SERVER` to the exact separately available stock `serve_lerobot_policy.py` path resolved by the pinned gate. Both the provided file and the actual gate-resolved/imported file must match the recipe digest; arbitrary relocation of owner-local native code is not supported. If these dependencies are not independently available and licensed, **stop before physical evaluation**. No public source URL for this owner-local evaluator is asserted.

A separate [standalone portable evaluation candidate](COSMOS3_PORTABLE_EVALUATION.md) now uses the native saved LeRobot WAM processor/PEFT loader, a Cosmos-specific PolicyWire backend and the Factory simulator guard path without owner-local sibling dependencies. The public-compatible training-anchor no-motion and dev4 stages still require actual GPU qualification; the historical external route is unchanged. No new score or external GPU reproduction is claimed.
