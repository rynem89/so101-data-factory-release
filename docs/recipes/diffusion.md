# Diffusion Policy H32 Recipe (`293.1M` Params)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![Diffusion Policy H32 Architecture](../../assets/media/arch/diffusion_architecture.svg)

**Diffusion Policy H32** (`293,052,524` trainable params) delivers balanced real-time smoothness and reliability on `handover` (`Clean100`, `locked40`, simulation only): **`28/40` `RW1650` Basket-Placement Success (Primary)** / **`28/40` `RW1650+retreat` (Retreat-Inclusive)** / **`28/40` `Strict1050`** at **`56.51 ms` mean / `63.60 ms` p95 (`4-seed preview`)** (`0.14×` of the `400 ms` `H=8` budget, `5.85 rad/s²` acc, `205.3 rad/s³` jerk).

- **Hosted on Hugging Face (public & ungated):** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema)
- **Download & evaluate directly:**
  ```bash
  .venv-train/bin/hf download rynem8/so101-newton-diffusion-clean100-ema --revision 8a390a162713dbf36a454667e4373f2839cd2646 --local-dir checkpoints/diffusion_28k
  python scripts/factory.py evaluate --task handover --model diffusion --split dev4 \
    --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --asset-root "$SO101_ASSET_ROOT" \
    --checkpoint checkpoints/diffusion_28k --record-videos failed --out outputs/eval_diff_dev4 --check
  ```
- **Dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Training environment:** [LeRobot v0.7.1 setup](../TRAINING_RECIPES.md#lerobot-v071-training-environment-setup) (`lerobot==0.7.1`, separate `.venv-train`)

## Architecture & Training Highlights

- **3× separate ResNet-18 encoders** (`SpatialSoftmax(32)`) + **temporal 1D U-Net (`[512, 1024, 2048]`)** with DDIM denoising (`100` train steps → `10` inference steps).
- **Two-frame velocity context (`n_obs=2`):** Conditions on 2 consecutive RGB triplets (resized `256×256`) and `2×12D` measured joint states, predicting `horizon=32` and executing `H=8`.
- **Training schedule:** `B=64 × 1`, `BF16`, EMA, `Adam(lr=1e-4, wd=1e-6, betas=[0.95, 0.999])`, staged continuation (`initial_12p5k → cont_16k → tail_32k`). Best observed checkpoint: **`28K EMA`** (`1.792M` anchors, `~21.9` passes, `5,611 s` active training / `~94 min` incl. init overhead on RTX 5090).

## Copy-Paste Training Command

```bash
python scripts/factory.py train --task handover --model diffusion --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --out outputs/diff_run --check
```

Replace `--check` with `--execute --explicit-go` when ready to launch on GPU. Direct recipe JSON: [`configs/diffusion_clean100.json`](../../configs/diffusion_clean100.json).

## Prompt & Data Contract

| Field | Used by Diffusion? | Notes |
|---|---|---|
| **3 MP4 streams (`480×480 @ 20 Hz`)** | **Yes** | `overview`, `left_wrist`, `right_wrist` (`n_obs=2`, resized `256×256`) |
| **`observation.state` (`12D` rad)** | **Yes** | Measured joint angles across 2 consecutive frames |
| **`action` (`12D` rad)** | **Yes** | Predicts `horizon=32`, executes `H=8` (`400 ms`) |
| **`meta/tasks.parquet` prompt** | **No** | Ignored (single-task visual policy) |

## GPU Hardware Scaling Table

Full cross-platform & RAM audit: [Hardware Compatibility Matrix](../HARDWARE_AND_PERFORMANCE.md). RTX 50-series GPUs are not required beyond VRAM/CUDA compatibility.

| GPU Class | VRAM | Batch × Accum | Effective Batch | Precision | Tier / Notes |
|---|---:|---|---:|---|---|
| **8 GB Laptop** | 8 GB | — | — | — | **`HOLD`** (`5.86 GB` decimal / `5.46 GiB` binary static before activations) |
| **12–16 GB GPU** | 12–16 GB | `16 × 4` / `32 × 2` *(direct `lerobot-train`)* | `64` | `BF16` | **Untested candidate** |
| **RTX 3090 / 4090** | 24 GB | `32 × 2` *(direct `lerobot-train`)* or `48–64 × 1` | `48–64` | `BF16` | **Recommended / Untested candidate** (`scripts/train_diffusion.py` takes `--batch-size` only) |
| **RTX 5090** | 32 GiB | **`64 × 1`** | **`64`** | **`BF16`** | **Minimum tested (verified reference)** (`18,034–18,455 MiB` total train; `15,678 MiB` eval w/ sim; PyTorch/server `Not recorded`) |
| **A100 40–80 GB** | 40–80 GB | `64 × 1`+ | `64`+ | `BF16` | **Untested candidate** |

> **What Breaks If Changed:** Fine-tuning on small off-center/corrective shards **drifts the 60 ResNet-18 BatchNorm layers (`180` buffers)**, regressing `dev8` from `6/8` → `3–4/8`. Always freeze BN running stats for small fine-tunes. Keep `flow_seed=0` and the saved normalizer tensors intact during evaluation.

## Offline Python Reload (Zero Network)

Verified strictly offline in `lerobot==0.7.1` (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` with an empty `TORCH_HOME`): clearing `cfg.pretrained_backbone_weights = None` prevents any `torchvision` ResNet-18 download and loads `523/523` tensors from `model.safetensors` with `max_abs_diff = 0.0` (`Diffusion_OFFLINE_RELOAD_OK=True`).

```python
from lerobot.configs import PreTrainedConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors

ckpt = "checkpoints/diffusion_28k"
cfg = PreTrainedConfig.from_pretrained(ckpt, local_files_only=True)
cfg.pretrained_backbone_weights = None  # zero-network: weights come directly from model.safetensors
cfg.device = "cpu"  # or "cuda:0"
policy = DiffusionPolicy.from_pretrained(ckpt, config=cfg, local_files_only=True).eval()
pre, post = make_pre_post_processors(
    cfg,
    pretrained_path=ckpt,
    preprocessor_overrides={"device_processor": {"device": cfg.device}},
    postprocessor_overrides={"device_processor": {"device": cfg.device}},
)
```

## License & Backbone Lineage

Original SO-101 contributions are **Apache-2.0** (`LICENSE`). Published checkpoints on [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) retain TorchVision's complete **BSD-3-Clause** license & copyright (`TORCHVISION_LICENSE`, [pytorch/vision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE)) and verbatim pretrained-model disclaimer ([terms](https://github.com/pytorch/vision#pre-trained-model-license)) for `resnet18-f37072fd.pth` / `ResNet18_Weights.IMAGENET1K_V1`. Hugging Face's `timm` project (`timm/resnet18.tv_in1k`, `timm/models/resnet.py`) labels this URL `bsd-3-clause` (factual ecosystem provenance, **not** direct written TorchVision authorization); precedents include `lerobot/act_aloha_sim_transfer_cube_human` and `armnet/busybox_push_green_button_diffusion_h16_ddim`. See [Assets & Licenses](../ASSETS_AND_LICENSES.md). Clean-room `--backbone` / random-init training remains supported.

## Measured `locked40` Progression (SIM Only)

**Metric Definitions (SIM Only):** **`RW1650` Basket-Placement Success (Primary)** = full pickup, handover, and settled cube in basket within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`RW1650+retreat` (Retreat-Inclusive)** = same basket completion **plus** 3 s resting home dwell. **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`.

| Checkpoint | **`RW1650` Basket (Primary)** | `RW1650+retreat` (Retreat-Inclusive) | `Strict1050` | Nom / Rnd (RW) | `Strict900` |
|---|---:|---:|---:|---:|---:|
| **Diffusion 28K EMA (best)** | **28/40 (70.0%)** | `28/40 (70.0%)` | **28/40 (70.0%)** | `17/20 · 11/20` | `25/40` |
| Diffusion 32K EMA | `27/40 (67.5%)` | `27/40 (67.5%)` | `25/40 (62.5%)` | `15/20 · 12/20` | `22/40` |
| Diffusion 16K EMA | `26/40 (65.0%)` | `26/40 (65.0%)` | `25/40 (62.5%)` | `16/20 · 10/20` | `21/40` |
| Diffusion 12.5K EMA | `24/40 (60.0%)` | `24/40 (60.0%)` | `21/40 (52.5%)` | `14/20 · 10/20` | `19/40` |

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
