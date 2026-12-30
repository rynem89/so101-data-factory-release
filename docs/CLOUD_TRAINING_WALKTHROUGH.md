# Colab training and private checkpoint return (owner-run walkthrough)

**Training only.** The native simulator lives on the separately qualified local machine. This notebook workflow is a reproducible candidate recipe; ACT and Diffusion were actually trained on the local RTX 5090, not through these Colab cells. No guarantee of hardware, time, cost, wheel resolution, or Drive throughput. For cloud limits see [official Colab FAQ](https://research.google.com/colaboratory/faq.html); for the supported Drive mount see [Colab I/O examples](https://colab.research.google.com/notebooks/io.ipynb). Do not sign in to another account or share your files. Use a private temporary runtime and owner-only storage only if the exact data/model/asset rights permit transfer. No NVIDIA robot USD/MDL needed for training.

## 1. Prepare and stage assets before paying for GPU time

On the desktop, keep the immutable private source snapshot, the separately authorized exact 306-file causal12 dataset or a verified current factory export, and cached torchvision ResNet18 backbone. Verify using the local recipe in [CLOUD_TRAINING](CLOUD_TRAINING.md#2-stage-data--cached-resnet-18-backbone-no-secrets-in-repo). If using your own separately generated corpus, use the custom-ablation recipe and manifest rather than calling it clean100. Do not upload HF tokens, Git credentials, private logs, simulator USD/MDL, or any unapproved asset. Preserve original bytes and SHA-256 manifests. A user-created archive may be staged with normal Drive upload, then downloaded in the notebook; confirm archive hash before extraction and reject unexpected paths/links, never extract arbitrary third-party archives. Source archive should contain the repository files only; data should remain external. Account consent for a private Drive mount belongs to the owner.

In a new Colab notebook select a qualified GPU only when ready; execute the following Python cell, approve the official consent if shown:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Use the Files UI or normal Drive interface to access your own preverified archives and unpack into a fresh local directory. Do not train directly on mounted Drive (ephemeral VM local storage is faster; Drive holds backups). Example layout after verified extraction: `/content/so101/factory`, `/content/so101/factory/datasets/clean100-causal12`, `/content/so101/factory/cache/resnet18-f37072fd.pth`. Check RAM, disk, actual GPU model, driver, and idle memory in a notebook shell:
```bash
%%bash
set -euo pipefail
nvidia-smi
free -h
df -h /content
```

## 2. Install isolated pinned LeRobot environment

Colab stock Python/Torch can change. Pin Python 3.12.16 and the native training stack independently of the notebook kernel (no simulator dependencies). If your runtime cannot resolve the pinned official wheels or lacks suitable driver/cuDNN/FFmpeg, **stop**; do not substitute a different model/precision or spend hours with no working training. Online dependency acquisition is a separate user action; the following is an install recipe, not a measured fresh Colab result.

```bash
%%bash
set -euo pipefail
cd /content/so101/factory
command -v uv
uv venv --python 3.12.16 .venv_train
uv pip install --python .venv_train/bin/python -r configs/requirements-lerobot.txt
.venv_train/bin/python -V
source .venv_train/bin/activate
uv pip check
```

If uv is missing, obtain it from the [official installation documentation](https://docs.astral.sh/uv/getting-started/installation/) under your approval. Confirm actual Torch CUDA runtime compatibility; do not suppress errors. CPU-only proofs and dataset hash verification after staging:

```bash
%%bash
set -euo pipefail
cd /content/so101/factory
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src"
P=.venv_train/bin/python
"$P" scripts/verify_dataset.py --dataset-dir datasets/clean100-causal12 --require-causal12-only
"$P" scripts/train_act.py --cpu-proof-adaptive-wsd
"$P" scripts/train_diffusion.py --cpu-proof-tail
```

Reference ACT recipe is B24×4, 96 effective, final remainder64, 1,792,000 actual draws/18,667 updates; Diffusion is B64, historical 28K best. Run the CPU dry-run and owner-guarded commands exactly as in [portable training commands](CLOUD_TRAINING.md#3-portable-training-commands-batch--accum--draws--vram-ceiling). Use a fresh output directory, explicit approved finite wall/VRAM budget, and confirm physical GPU capacity before the full run. The RTX5090 thresholds and speeds are not Colab qualifications. Change batch/recipe only as a separate validated experiment; do not silently resume across changed sample order or batch. For Diffusion stages use initial_12p5k → cont_16k → tail_32k and the prior complete checkpoint under `--source-checkpoint`; see actual CLI `--help`. The native resume CLI reads the saved dataset root from train_config.json (it does not override dataset.root on resume). Therefore preserve that path across sessions or HOLD for a separately reviewed relocation adapter; do not silently edit private source configs or claim cross-host exact resume. No evaluation in Colab is qualified.

## 3. Return only completed checkpoints, exactly and privately

The historical inference artifacts were ACT final EMA `checkpoints/d1792000_u018667/pretrained_model_ema/model.safetensors` SHA-256 `559441ef364e737d657caa19436fdd7531ebc3605e2ed61b00c7072c2ef9d21c`, Diffusion selected EMA `checkpoints/028000/pretrained_model_ema/model.safetensors` SHA-256 `bdd5f5b41679a3a8e9077b39a1a8606767febe9639803a3716e2009465c98a3b`. Their exact weights and data are not bundled. New runs will have different hashes; do not use the reference hashes as expected outputs from a fresh run.

Preserve two separate forms:
- **Full resumable checkpoint**: ACT adaptive committed directory has raw+EMA, training_state.pt, rng_state.pt, checkpoint_receipt.json (receipt binds 14 hashed files plus receipt itself). Diffusion has raw+EMA including train_config.json and training_state/ (optimizer, RNG, EMA, scheduler, training-step state), tail LR receipt when present. Keep these full private, including any saved private paths, and verify native resume in a new directory; EMA-only cannot resume optimizer/draw trajectory. Never copy an in-progress directory or overwrite a previous checkpoint. Wait for a committed ACT receipt or completed Diffusion save/owner evidence; do not infer success from filename alone.
- **Inference-only bundle**: exactly config.json, model.safetensors, policy_preprocessor.json, policy_postprocessor.json, policy_preprocessor_step_3_normalizer_processor.safetensors and policy_postprocessor_step_0_unnormalizer_processor.safetensors for both selected historical checkpoints (always use exactly the actual saved processor filenames for new runs). Do not include private train_config.json, optimizer/RNG state or anything unrelated. Preserve saved state/action statistics and original input order. Verify existing filenames in each model's processor before staging.

The following **owner-run Python cell** copies a completed, explicitly chosen checkpoint directory to a fresh owner-private folder and verifies every regular file. It has no network/credential logic beyond the already consented Drive filesystem. Do not run it until the training owner confirms the milestone completed; for every milestone set a new destination and run again. It refuses source symlinks, checks SHA-256, uses a temporary sibling directory and only marks complete after the copy; Drive filesystem rename is not an atomic durability guarantee, so verify from the desktop too. Allow enough time/space for multi-GB optimizer/EMA returns; a stopped runtime cannot recover unsaved files.

```python
from pathlib import Path
import hashlib, json, shutil
src = Path('/content/so101/factory/outputs/train/act_adaptive_1792k/checkpoints/d1792000_u018667')
dst = Path('/content/drive/MyDrive/so101_private_returns/my_run/d1792000_u018667')
tmp = dst.with_name(dst.name + '.incomplete')
assert src.is_dir() and not src.is_symlink() and not dst.exists() and not tmp.exists()
files = sorted(src.rglob('*'))
assert not any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in files)
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def inventory(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
expected = inventory(src)
assert expected and 'RETURN_SHA256.json' not in expected
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(src, tmp)
assert inventory(tmp) == expected == inventory(src)
with (tmp / 'RETURN_SHA256.json').open('x') as f:
    json.dump(expected, f, indent=2)
tmp.rename(dst)
print('Verified copied files:', len(expected), 'manifest:', sha(dst / 'RETURN_SHA256.json'))
```

Return the folder to your desktop through your normal private Drive download. On the desktop repeat the inventory hash check against RETURN_SHA256.json and compare the manifest SHA printed by the source notebook. Keep the original owner/checkpoint receipt alongside. Store the transport manifest **outside** the actual native checkpoint directory before strict native resume (the ACT verifier requires an exact file set). For a separately prepared private inference-only directory use the actual CPU manifest tool:

```bash
python3 scripts/export_checkpoint_bundle.py --policy-type act   --checkpoint-dir ./local_inference_bundle   --expected-weights-sha256 <actual_checkpoint_weights_sha256>   --out-manifest ./local_inference_manifest.json
```

Then reload the saved processor/native policy on the local compatible training environment and use guarded N1/no-motion prerequisites before dev/locked evaluation. The manifest itself is not a score or authorization for redistribution. Do not edit source file contents to silence the manifest privacy audit. Public upload is still HOLD; see [ASSETS_AND_LICENSES](ASSETS_AND_LICENSES.md).

## 4. End session deliberately

Check actual training owner exit/guard receipts and all returned bytes/required files, then disconnect/delete the Colab runtime using the official UI and independently confirm runtime state/usage stopped. On failures, retain the last complete verified checkpoint and record failure reason; do not repeatedly allocate blindly. A notebook disconnect, Python exception, shell EXIT trap, or Drive copy alone does **not** guarantee provider billing has stopped. For uncertain quota/runtime pricing see current provider account and official documents before starting.
