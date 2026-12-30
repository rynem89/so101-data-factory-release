# Centered-forward loaded-box transfer

Both stock SO-101 arms jointly lift an open handled container, move it **150 mm straight forward** onto a centered 120 mm-high shelf, release in a measured right-first sequence, and return home without spilling any of the twenty independent loose hex nuts. Source-specific scene: box starts `(0,-0.15,0)` m, shelf top `(0,0,0.12)` m, original stock task-local parallel mounts; these are not the canonical cube-handover pedestal positions. The 290×150 mm shelf top stands on four real legs. Both hands grip physically modeled, balanced end-wall tabs. The original 224×88×24 mm inner cavity and original source nut geometry are retained; mass/inertia reflect the visible 44×16×34 mm tabs. Loaded mass 75.1416 g. This is an explicitly adapted source task, not exact AIRSEAI benchmark parity.

## Actual verified local single source

- Native guarded expert passed **1/1, 843 controls and 5,298 physics steps**, all 5,058 task substeps checked, no native guard failures, all twenty payload parts retained, both arms home and 2.15 s terminal dwell.
- The same run captured all three actual synchronized 480×480 OVRTX RGB streams at 20 Hz, 843 rows each, verified actual applied 12D joint targets, causal proprioception, and full object-state audit. CPU standard LeRobot v3 export passed one episode/843 rows; complete decode found no black or ≥1 s frozen frame sequence and no PTS drift.
- Static native GUI separately passed **550 render updates, zero counted physics steps**, full perspective with sidebar hidden, all three actual initial sensor views. No expert actions or dataset from static inspection.
- This checkout reproduces that one exact local source with measured native guards and current factory workflow. CPU validation of this integration is not a fresh native qualification or multi-seed success rate. Arbitrary scenes, generic seed randomization, generic Stage 1/2 admission and training are not implied. Source-specific capture→CPU export is supported, not generic replay/export.

Source reference is AIRSEAI `5d69bbfb96677e5fd52b4fd60b5824c17de68ce6` (original loaded-box task). No original scene/model/data or third-party asset rights are granted by this code. The private external source bundle carries the precise adapted assets, initial-state source, expert tape and actual local receipts; none are committed or downloaded by the repository. Keep licensed/local robot assets and exact source receipts outside Git. The expert tape is a static candidate command sequence generated for this exact geometry; the real source executor checks measured stage boundaries, genuine four-pad grasp, synchronized rigid carry, support, slow sequential release, no spill, full native joint/torque/collision safety and terminal retreat. There is no object attachment or post-reset object pose writing.

## 1. Prepare the authorized exact local source bundle

Use the exact, separately provided local forward task artifacts. `prepare` rejects missing, changed or alternate assets/receipts. It does not generate or download assets. The local asset root contains the canonical cooked native hull USD and analytical camera manifest from [asset preparation](ASSETS_AND_LICENSES.md).

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=""
python scripts/prepare_handled_box_source.py \
  --asset-dir /path/to/exact/forward/assets \
  --reset /path/to/exact/source-reset.json \
  --plan /path/to/exact/forward-expert-tape.npz \
  --prior-native-receipt /path/to/exact/forward/receipt.json \
  --prior-owner-receipt /path/to/exact/forward.owner.json \
  --prior-export-receipt /path/to/exact/source_export_receipt.json \
  --prior-static-dir /path/to/exact/forward-static-proof \
  --out /path/to/private/forward-source-bundle
```

## 2. Inspect the workspace and three real initial cameras

CPU preflight (no file writes beyond runtime temporary cache, no GPU, no physics):

```bash
CUDA_VISIBLE_DEVICES="" python scripts/preview_handled_box_source.py \
  --source /path/to/private/forward-source-bundle \
  --robot-asset-root /path/to/portable_dual_assets
```

On the qualified local X11 GPU desktop only, with no other GPU job and the exact preflight `code_sha256`, choose one native initial view. All three original sensors are captured before any requested view selection. The perspective is a separate inspector, not a replacement for training cameras.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/preview_handled_box_source.py --execute --explicit-go \
  --code-sha <exact-preflight-code-sha> --view perspective \
  --source /path/to/private/forward-source-bundle \
  --robot-asset-root /path/to/portable_dual_assets \
  --out /path/to/fresh/forward-static-view
```

Select `overview`, `left_wrist`, or `right_wrist` instead of `perspective` to inspect that native camera. Static initialization verifies all physical source bodies and both arm roots, then renders without counted physics steps or any expert/policy commands. All objects visible; no inactive storage object is added or hidden. The full mapped Newton RTX viewer starts with no sidebar/picking. Evidence stays local, not a dataset.

## 3. Run the exact measured expert and record the demonstration

CPU preflight verifies source tape, assets, three cameras and native contact graph:

```bash
CUDA_VISIBLE_DEVICES="" python scripts/run_handled_box_source.py --preflight \
  --source /path/to/private/forward-source-bundle \
  --robot-asset-root /path/to/portable_dual_assets
```

The native owner runs one headless real expert trajectory with actual physics and three-camera recording concurrently (no second GPU replay). Copy the source code digest from the preflight; use a fresh output path:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/run_handled_box_source.py --execute --explicit-go \
  --code-sha <exact-preflight-code-sha> \
  --source /path/to/private/forward-source-bundle \
  --robot-asset-root /path/to/portable_dual_assets \
  --out /path/to/fresh/forward-diagnostic
```

Owner bounds: canonical exclusive lock, total cap24,576 MiB, local desktop idle cap5,120 MiB for source run (reviewed desktop reservation only, no other compute process), host24/20 GiB, wall600 s. Static owner defaults4,096 MiB idle; only explicitly use 5,120 for reviewed desktop reservation. Do not bypass these checks or overlap another GPU job. If any physical guard, measured boundary, source, camera or causal contract fails, HOLD and do not export. A CPU preflight alone does not qualify native outcomes. The supported moving expert is headless; an interactive moving-box GUI is not qualified in this source route.

## 4. Standard LeRobot v3 export (CPU only)

After the native physical + three-camera owner exits successfully, verify the exact owner digest, then convert the actual capture without replay:

```bash
CAPTURE=/path/to/fresh/forward-diagnostic
OWNER="$CAPTURE.owner.json"
CUDA_VISIBLE_DEVICES="" python scripts/export_handled_box_source.py --explicit-go \
  --capture "$CAPTURE" --owner "$OWNER" \
  --owner-sha "$(sha256sum "$OWNER" | cut -d' ' -f1)" \
  --out /path/to/fresh/forward-n1-export
```

The CPU converter independently binds exact native owner, source and code, measured guard/terminal state, reset, actual observations and actions, three copied video byte hashes and full decoded RGB/PTS/black/freeze checks. It writes standard LeRobot v3 data with three H.264 camera streams, actual applied 12D absolute joint target in radians and deployable 36D causal proprioception, with full dynamic body states isolated in a sibling audit folder (never in actor columns). Only claim an exported single source episode when the actual `source_export_receipt.json` reports `PASS_SOURCE_SPECIFIC_LEROBOT_V3_N1_ONLY`. No training is run.
