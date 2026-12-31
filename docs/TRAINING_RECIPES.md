# Training recipes: ACT, Diffusion and Cosmos3-Edge

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Hardware & Performance](HARDWARE_AND_PERFORMANCE.md) · [Cosmos3-Edge Deep Dive](COSMOS3_EDGE_RANK32.md) · [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md)

Start with [Quickstart](QUICKSTART.md) for the simulator, dataset and separate training Python environment. This page explains what each policy learns, how our benchmark recipes differ, and how to choose a starting configuration. All results below are **simulation only**, for the same dual SO-101 red-cube handover into a basket. For hardware sizing and speed tuning, see [Hardware and performance](HARDWARE_AND_PERFORMANCE.md).

> **VLAs (GR00T N1.7, π0.5, X-VLA):** Vision-Language-Action models consume the **exact same LeRobot v3 export** (`3 × 480×480` RGB @ 20 Hz + `12D` state/action + `meta/tasks.parquet` prompt). Adapter recipes and benchmarks are **actively in progress** — see [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md).

## What Made Training Fast & What Breaks If Changed

| Policy | Key Speed / Quality Wins | Common Pitfalls (What Breaks) |
|---|---|---|
| **ACT** (`adaptive_1792k`) | `bf16_fp32loss` + `fast_equiv` kernel mode + `torchcodec` (`workers=8`), batch `24×4=96`, draw-indexed WSD, EMA (`decay=0.9985`). Reached `1.792M` draws in `~100.5 min` (`~9.1 GiB` reserved peak on RTX 5090). | Pure BF16 loss causes **KL cancellation / negative losses**. Swapping to a larger physical batch without measuring can bottleneck video decode. |
| **Diffusion** (`28k EMA`) | Dedicated ResNet-18 per camera, BF16 + EMA, `B=64` with `num_workers=6`. Staged continuation `initial_12p5k → cont_16k → tail_32k` (`~94 min` cumulative to 28K, `~18.5 GiB` peak). | Fine-tuning on small off-center/corrective mixes **drifts ResNet-18 BatchNorm stats** (`60` BN layers / `180` buffers), regressing `dev8` from `6/8` → `3–4/8`. Freeze BN stats for small fine-tunes. |
| **Cosmos3-Edge** (`r32 EMA`) | LoRA `r=32, α=64, dropout=0` on 112 attention projections + 5 full action interface tensors (`21.30M` trainable / `229` tensors), BF16 + PowerEMA. Reached **29/40 RW** on **`~256K` draws (`3.37` passes)**! | Changing LoRA rank silently invalidates resume. Passing a mismatched `task_prompt` or dropping the saved native processor breaks inference. |

## GPU Hardware Training Table

*Starting configurations for `--data-profile fresh`. RTX 5090 (32 GB) numbers are verified reference measurements; other rows are candidate starting settings — always test a short run first and set `--vram-cap` below your card's total VRAM.*

| GPU Class | VRAM | ACT (`phys × accum`) | Diffusion (`batch_size`) | Cosmos3-Edge (`phys × accum`) | Precision / Adaptation |
|---|---:|---|---|---|
| **RTX 3090** | 24 GB | `16 × 6` (eff `96`) | `32`–`48` (grad accum `2` if needed) | `2 × 4` (eff `8`, check peak) | BF16 (+ FP32 loss for ACT) · LoRA r32 / EMA |
| **RTX 4090** | 24 GB | `24 × 4` (eff `96`) | `48`–`64` | `2 × 4`–`4 × 2` (eff `8`) | BF16 (+ FP32 loss for ACT) · LoRA r32 / EMA |
| **RTX 5090** | 32 GB | **`24 × 4`** (eff `96`, `~9.1 GiB` peak) | **`64 × 1`** (`~18.5 GiB` peak) | **`4 × 2`** (eff `8`, **reference**) | BF16 (+ FP32 loss for ACT) · LoRA r32 / PowerEMA |
| **A100 40–80 GB** | 40–80 GB | `32 × 3` or `48 × 2` (eff `96`) | `64 × 1` (larger if tuned) | `4 × 2` or `8 × 1` (eff `8`) | BF16 (+ FP32 loss for ACT) · LoRA r32 / PowerEMA |

## 1. Same robot, different policies

```text
Three synchronized RGB views + actual 12 joint positions at 20 Hz
            |                       |                         |
      ACT Transformer     Diffusion action UNet       Cosmos3-Edge WAM
            |                       |                 + language prompt
            |                       |                         |
        H30 actions             H32 actions               H16 actions
            +-----------------------+-------------------------+
                         execute next 8 actions (0.4 s)
                              observe again
```

Each action is 12 absolute joint **targets in radians**, ordered left six then right six (five arm joints and jaw each). RGB input is three 480×480 streams in the order overview, left wrist, right wrist. Models apply their own saved resize and normalization. The factory exports LeRobot v3 Parquet, metadata and synchronized H.264 video. Actual measured 12D joint position is the observation; future target actions are learning labels, never observation inputs. The supported ACT/Diffusion input is 12D state and RGB only. Do not feed auxiliary 36D or action-delta fields to the policy. The causal12 corpus contains the same task data without the 36D auxiliary observation. See [dataset contract](DATA_AND_CLEAN100.md).

| Policy | What it learns | When to try it |
|---|---|---|
| **ACT** | Shared ResNet18 image features + a conditional variational autoencoder (training) and Transformer; predicts a block of joint commands in one forward pass. | Small, fast training/inference baseline and straightforward comparison of demonstrations. |
| **Diffusion** | Separate ResNet18 vision features per camera and temporal 1D UNet; learns to denoise a sequence of joint commands conditioned on two recent observations. | Strong image-based baseline for smooth, multimodal action chunks; iterative inference costs more. |
| **Cosmos3-Edge** | A pretrained world-action model (WAM) adapts a generation stream trained with video and action objectives, with images, measured joint state and task text. | When language-conditioned behavior and reuse of a large pretrained model matter. More demanding runtime and checkpoint provenance. |

ACT and Diffusion receive no task prompt. They learn from a task-specific dataset; swapping a prompt cannot make them multi-task. Cosmos consumes a fixed exact handover instruction in this recipe. This does **not** establish multi-task generalization. Read [ACT paper](https://arxiv.org/abs/2304.13705), [Diffusion Policy paper](https://arxiv.org/abs/2303.04137), and [NVIDIA Cosmos model reference](https://docs.nvidia.com/cosmos/latest/cosmos3/model_reference.html) for the original architectures.

**What LoRA rank means.** Instead of updating all pretrained weights, low-rank adaptation learns a small pair of matrices whose product changes selected layers. Rank is their internal dimension; higher rank increases capacity and trainable parameters, not necessarily performance. Our Cosmos recipe uses rank32, alpha64, dropout0 on 112 generation attention projections, and separately trains the full five action interface tensors. Total: **21,303,296 trainable parameters in 229 tensors**; the rest of the 4.6B base is not trained. It is not the same as full-model fine-tuning. Changing rank requires fresh adaptation or an explicitly qualified migration, not silently resuming a different architecture.

## 2. Verified benchmark winners and exposure

All used 100 certified normal demonstrations (82,527 frames, 20 Hz), not corrective demos. Diffusion and ACT train from the native LeRobot ResNet18 initialization; Cosmos uses pinned pretrained base and tokenizer. Use an authorized verified causal12 corpus or a newly generated dataset for new adaptation. Frozen benchmark identity and corpus differences are in [reproducibility](REPRODUCIBILITY.md).

| Setting | ACT adaptive | Diffusion 28K | Cosmos rank32 32K |
|---|---:|---:|---:|
| Observation context | 1 frame per view | 2 frames per view | 1 frame per view + text |
| Predicted / executed action chunk | 30 / 8 | 32 / 8 | 16 / 8 |
| Trainable parameters | 51.57M | 293.05M | 21.30M (adapter + action interface) |
| Physical batch × accumulation | 24 × 4 | 64 × 1 | 4 × 2 |
| Applied optimizer updates | 18,667 | 28,000 | 32,000 |
| Real sampled anchors | 1,792,000 | 1,791,391 (nominal 1,792,000) | 255,997 (64,000 microiterations) |
| Eligible anchors | 79,627 | 81,827 | 76,027 |
| Window-equivalent passes | 22.50 | 21.89 | 3.367 |
| Optimizer | AdamW, draw-indexed WSD | Adam, warmup/cosine then low-LR tails | AdamW, 500 applied warmup then linear decay |
| Learning rates | main 6.124e-5; backbone 1.225e-5 | initial 1e-4; final tail peak 1.2e-5 | LoRA 5e-4; action 2.5e-4 |
| Precision / evaluation weights | BF16 + FP32 loss / EMA | BF16 / EMA | BF16 acceleration / PowerEMA |
| **Strict1050 / strict900 / relaxed RW+retreat** | **18/40 / 17/40 / 20/40** | **28/40 / 25/40 / 28/40** | **28/40 / 27/40 / 29/40** |

**Metric definitions (SIM):** strict1050 = full pickup, handover, basket placement, both arms home, verified lift/handover support (3 s each), 3 s final rest/home; in-jaw slip >5 mm or >10° fails strict. Deadline 52.5 s (strict900 is the same requirements by 45 s). Relaxed RW+retreat = deadline 82.5 s, slip logged but not itself automatic failure, clean basket settle 0.5 s and simultaneous cube rest + both arms home for 3 s. Same physical guards throughout; not real hardware results. ACT selected using separate dev8; Diffusion and the final Cosmos32K scores use a previously accessed 40-seed cohort and are retrospective, not untouched holdouts. See [evaluation and results](EVALUATION_AND_RESULTS.md). Differences in pretraining, learning objectives, eligible windows and exposure preclude a claim of general model superiority.

**Batch vs steps:** gradient accumulation combines multiple microbatches before one optimizer update; effective batch = physical batch × accumulation when all are full. Real final/partial batches may be smaller. Equivalent exposure = observed sampled anchors / eligible anchors, not the number of demos or the total raw frame count. Changing batch at fixed updates changes exposure and optimizer behavior. Larger physical batch may reduce speed if decoding or memory bandwidth dominates. Keep data, effective batch, LR schedule and actual sample receipts fixed for controlled comparisons. EMA is a smoothed copy used for inference; it is not a complete resume checkpoint. Preserve raw parameters, optimizer, scheduler, EMA, RNG and sample cursor.

## 3. Run training (`factory.py train`)

Use the unified CLI for fresh training across all four tasks (`handover`, `stack`, `sorting`, `box`). Replace `--check` with `--execute --explicit-go` when ready to run on GPU.

```bash
# ACT (Adaptive v2)
python scripts/factory.py train --task handover --model act --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --out outputs/act_run --check

# Diffusion (EMA)
python scripts/factory.py train --task stack --model diffusion --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --backbone /path/to/resnet18-f37072fd.pth --out outputs/diff_run --check

# Cosmos3-Edge rank32 (LoRA + action heads)
python scripts/factory.py train --task sorting --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$MANIFEST" --manifest-sha "$SHA" \
  --hub-cache /path/to/hf/hub --updates 1000 --save-every-applied 500 \
  --cpu-receipt outputs/cosmos_cpu.json --out outputs/cosmos_run --check
```

### Private Hugging Face Models & Data
- **Clean100 dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Corrective80 dataset (separate recovery corpus):** [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12)
- **Cosmos3-Edge R32 EMA adapter:** [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema)
- **Diffusion H32 EMA:** [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema)
- **ACT Adaptive v2 EMA:** [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema)

<details>
<summary>Advanced: direct low-level trainer commands (custom batch / continuation / ablation flags)</summary>

See [Factory CLI](FACTORY_CLI.md) and [Cosmos3-Edge Rank32](COSMOS3_EDGE_RANK32.md) for full flag definitions.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_act.py --recipe adaptive_1792k --custom-ablation \
  --dataset-dir "$DATA" --sha256-manifest "$MANIFEST" --backbone-path "$BACKBONE" \
  --output-dir "$ACT_OUT" --phys-batch 24 --eff-batch 96 --target-draws 1792000 \
  --milestone-draws 1536000,1792000 --precision bf16_fp32loss --kernel-mode fast_equiv \
  --video-backend torchcodec --lr-scale-mode sqrt --workers 8 --prefetch 2 --dry-run
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_diffusion.py --stage initial_12p5k --custom-ablation \
  --dataset-dir "$DATA" --sha256-manifest "$MANIFEST" --backbone-path "$BACKBONE" \
  --output-dir "$DIFF_OUT" --batch-size 64 --num-workers 6 --dry-run
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" \
  --hub-cache "$HUB" --out "$COSMOS_OUT" --mode cpu-preflight --cpu-receipt "$CPU_RECEIPT"
```

The verified Diffusion winner used continuation segments `initial_12p5k → cont_16k → tail_32k` with the 28K EMA checkpoint selected. Reference hyperparameters: [ACT adaptive JSON](../configs/act_adaptive_1792k_clean100.json), [Diffusion JSON](../configs/diffusion_clean100.json), [Cosmos JSON](../configs/cosmos_rank32_clean100.json).
</details>

## 4. Evaluate before choosing a checkpoint

Start on `dev4` or `dev8`, then run `locked40` (`20` nominal + `20` randomized) on `handover`:

```bash
python scripts/factory.py evaluate --task handover --model cosmos --split locked40 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" \
  --checkpoint /path/to/ema_bundle --dataset /path/to/clean100 \
  --hub-cache /path/to/hf/hub --out outputs/eval_cosmos_40 --check
```

See [Evaluation & Results](EVALUATION_AND_RESULTS.md) for wiring closed-loop evaluation on `stack`, `sorting`, `box`, or custom tasks.

[← Back to README](../README.md) · [Quickstart](QUICKSTART.md)
