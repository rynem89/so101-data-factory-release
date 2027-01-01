# ACT Adaptive v2 Recipe (`51.6M` Params)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![ACT Adaptive v2 Architecture](../../assets/media/arch/act_architecture.svg)

**ACT Adaptive v2** (`51,573,644` params) has the **lowest measured `4-seed preview` policy latency** (`21.50 ms` mean / `22.03 ms` p95) on the flagship `handover` benchmark (`Clean100`, `locked40`, simulation only): **`20/40` `RW1650` Basket-Placement Success (Primary)** / **`20/40` `RW1650+retreat` (Retreat-Inclusive)** / **`18/40` `Strict1050`** (`0.05×` of the `400 ms` `H=8` budget, `~9.1 GiB` VRAM).

- **Hosted on Hugging Face (public & ungated):** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema)
- **Download & evaluate directly:**
  ```bash
  .venv-train/bin/hf download rynem8/so101-newton-act-clean100-ema --revision 5e8cebc8ce7eda30864365c9883958cfc01ec3af --local-dir checkpoints/act_adaptive_ema
  python scripts/factory.py evaluate --task handover --model act --split dev4 \
    --python "$SIM_PY" --lerobot-python "$TRAIN_PY" --asset-root "$SO101_ASSET_ROOT" \
    --checkpoint checkpoints/act_adaptive_ema --record-videos failed --out outputs/eval_act_dev4 --check
  ```
- **Dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Training environment:** [LeRobot v0.7.1 setup](../TRAINING_RECIPES.md#lerobot-v071-training-environment-setup) (`lerobot==0.7.1`, `torchcodec`, separate `.venv-train`)

## Why Naive ACT Scored `0/40` & What Fixed It

Legacy all-BF16 ACT training (`B=8`, `256K` draws) hit **negative KL loss cancellation** and scored `0/40`. Four fixes moved it to `20/40` RW (`18/40` strict):
1. **`bf16_fp32loss`:** Computes KL (`kl_weight=10.0`) and L1 losses strictly in FP32 (`min_kld_loss=4.214e-05`, zero negative losses).
2. **`torchcodec` + `fast_equiv` (`workers=8`):** Removes video decode stalls (`1.792M` draws in `~100.5 min`).
3. **Effective batch `24×4=96` + draw-indexed WSD LR:** `sqrt` scaling (`lr_main=6.124e-5`, `lr_backbone=1.225e-5`, warmup `32K`, stable `1504K`, decay `512K`, `min_lr_ratio=0.1`).
4. **EMA (`decay=0.9985`):** Stabilized closed-loop rollouts; selected on disjoint **`dev8`**.

## Copy-Paste Training Command

```bash
python scripts/factory.py train --task handover --model act --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --video-backend torchcodec --out outputs/act_run --check
```

Replace `--check` with `--execute --explicit-go` when ready to launch on GPU. Direct recipe JSON: [`configs/act_adaptive_1792k_clean100.json`](../../configs/act_adaptive_1792k_clean100.json).

> **Windows 11 Video Decoder Note:** Upstream TorchCodec requires **FFmpeg 4–9 Full Shared** DLLs (`avcodec-*.dll`, `avformat-*.dll`, `avutil-*.dll`) on `PATH` — FFmpeg **Essentials** builds lack shared DLLs. Verify with `python scripts/check_env.py` (runs a real synthetic `480×480@20` encode/decode probe) or pass **`--video-backend pyav`** as a clean portable fallback.

## Prompt & Data Contract

| Field | Used by ACT? | Notes |
|---|---|---|
| **3 MP4 streams (`480×480 @ 20 Hz`)** | **Yes** | `overview`, `left_wrist`, `right_wrist` (`n_obs=1`) |
| **`observation.state` (`12D` rad)** | **Yes** | Measured joint angles only (left 6, right 6) |
| **`action` (`12D` rad)** | **Yes** | Predicts `chunk_size=30`, executes `H=8` (`400 ms`) |
| **`meta/tasks.parquet` prompt** | **No** | Ignored (single-task visual policy) |

## GPU Hardware Scaling Table

Full cross-platform & RAM audit: [Hardware Compatibility Matrix](../HARDWARE_AND_PERFORMANCE.md). RTX 50-series GPUs are not required beyond VRAM/CUDA compatibility.

| GPU Class | VRAM | Physical × Accum | Effective Batch | Precision | Tier / Notes |
|---|---:|---|---:|---|---|
| **RTX 4070 Laptop** | 8 GB | `8 × 12` | `96` | `bf16_fp32loss` | **Bounded 50-update probe Verified** (`c74a2c3`, PyAV, `Clean100`, `3,624 MiB` PyTorch res. / `4,558 MiB` peak driver GPU, `13.79 GiB` min free RAM, `152.57 s`, `0.384 updates/s`, real EMA saved) |
| **RTX 3090 / 4090** | 24 GB | `16 × 6` / `24 × 4` | `96` | `bf16_fp32loss` | **Recommended / Untested candidate** (`workers=6–8`) |
| **RTX 5090** | 32 GiB | **`24 × 4`** | **`96`** | **`bf16_fp32loss`** | **Minimum tested (verified reference)** (`9,100 MiB` res.; `12,104 MiB` total train; `14,982 MiB` eval w/ sim; `714 MiB` server *(inference-only)*) |
| **A100 40–80 GB** | 40–80 GB | `32 × 3` / `48 × 2` | `96` | `bf16_fp32loss` | **Untested candidate** (higher decode worker budget) |

> **What Breaks If Changed:** Reverting from `bf16_fp32loss` to pure BF16 re-introduces negative KL collapse (`0/40`). Increasing physical batch beyond `24` can starve CPU video decoding without additional workers. Do not enable `temporal_ensemble_coeff` without re-evaluating against the `H=8` baseline.

## Offline Python Reload (Zero Network)

Verified strictly offline in `lerobot==0.7.1` (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` with an empty `TORCH_HOME`): clearing `cfg.pretrained_backbone_weights = None` prevents any `torchvision` ResNet-18 download and loads `234/234` tensors from `model.safetensors` with `max_abs_diff = 0.0` (`ACT_OFFLINE_RELOAD_OK=True`).

```python
from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

ckpt = "checkpoints/act_adaptive_ema"
cfg = PreTrainedConfig.from_pretrained(ckpt, local_files_only=True)
cfg.pretrained_backbone_weights = None  # zero-network: weights come directly from model.safetensors
cfg.device = "cpu"  # or "cuda:0"
policy = ACTPolicy.from_pretrained(ckpt, config=cfg, local_files_only=True).eval()
pre, post = make_pre_post_processors(
    cfg,
    pretrained_path=ckpt,
    preprocessor_overrides={"device_processor": {"device": cfg.device}},
    postprocessor_overrides={"device_processor": {"device": cfg.device}},
)
```

## License & Backbone Lineage

Original SO-101 contributions are **Apache-2.0** (`LICENSE`). Published checkpoints on [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) retain TorchVision's complete **BSD-3-Clause** license & copyright (`TORCHVISION_LICENSE`, [pytorch/vision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE)) and verbatim pretrained-model disclaimer ([terms](https://github.com/pytorch/vision#pre-trained-model-license)) for `resnet18-f37072fd.pth` / `ResNet18_Weights.IMAGENET1K_V1`. Hugging Face's `timm` project (`timm/resnet18.tv_in1k`, `timm/models/resnet.py`) labels this URL `bsd-3-clause` (factual ecosystem provenance, **not** direct written TorchVision authorization); precedents include `lerobot/act_aloha_sim_transfer_cube_human` and `armnet/busybox_push_green_button_diffusion_h16_ddim`. See [Assets & Licenses](../ASSETS_AND_LICENSES.md). Clean-room `--backbone` / random-init training remains supported.

## Measured `locked40` Summary (SIM Only)

**Metric Definitions (SIM Only):** **`RW1650` Basket-Placement Success (Primary)** = full pickup, handover, and settled cube in basket within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`RW1650+retreat` (Retreat-Inclusive)** = same basket completion **plus** 3 s resting home dwell. **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`.

| Checkpoint | **`RW1650` Basket (Primary)** | `RW1650+retreat` (Retreat-Inclusive) | `Strict1050` | Nom / Rnd (RW) | Exposure | Policy Latency (`mean / p95`) |
|---|---:|---:|---:|---:|---:|---:|
| **ACT Adaptive v2 EMA** | **20/40 (50.0%)** | `20/40 (50.0%)` | **18/40 (45.0%)** | `8/20 · 12/20` | `1.792M` (`22.5×`) | **`21.50 / 22.03 ms`** (`0.05×` RT) |
| Legacy ACT 32K (all-BF16) | `0/40 (0.0%)` | `0/40 (0.0%)` | `0/40 (0.0%)` | `0/20 · 0/20` | `256K` | — |

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
