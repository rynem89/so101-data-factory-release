# Training recipes: ACT, Diffusion and Cosmos3-Edge

Start with [Quickstart](QUICKSTART.md) for the simulator, dataset and separate training Python environment. This page explains what each policy learns, how our benchmark recipes differ, and how to choose a starting configuration. All results below are **simulation only**, for the same dual SO-101 red-cube handover into a basket. For hardware sizing and speed tuning, see [Hardware and performance](HARDWARE_AND_PERFORMANCE.md).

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

## 3. Run training with the current scripts

Use the common [Factory CLI](FACTORY_CLI.md) for dataset, training and evaluation; the exact native commands below are useful for model-specific configuration. In the factory root, use the pinned native LeRobot interpreter from [Quickstart](QUICKSTART.md) and [requirements](../configs/requirements-lerobot.txt). Set local variables below to existing paths. Keep GPU work offline and give each run a fresh output directory. Obtain the required pretrained assets directly from their providers and comply with their licenses; no base model is bundled.

```bash
# Set these paths to actual local files first (no angle-bracket placeholders).
# TRAIN_PY, DATA, MANIFEST, BACKBONE, ACT_OUT, DIFF_OUT, HUB, COSMOS_OUT
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# ACT adaptive recipe (safe preview)
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_act.py --recipe adaptive_1792k --custom-ablation \
  --dataset-dir "$DATA" --sha256-manifest "$MANIFEST" --backbone-path "$BACKBONE" \
  --output-dir "$ACT_OUT" --phys-batch 24 --eff-batch 96 --target-draws 1792000 \
  --milestone-draws 1536000,1792000 --precision bf16_fp32loss --kernel-mode fast_equiv \
  --video-backend torchcodec --lr-scale-mode sqrt --workers 8 --prefetch 2 --dry-run
# Diffusion initial segment (safe preview)
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" scripts/train_diffusion.py --stage initial_12p5k --custom-ablation \
  --dataset-dir "$DATA" --sha256-manifest "$MANIFEST" --backbone-path "$BACKBONE" \
  --output-dir "$DIFF_OUT" --batch-size 64 --num-workers 6 --dry-run
```

Use the actual dataset's own byte manifest. The commands above explicitly label new experiments with `--custom-ablation`; exact historical-corpus mode is reserved for its distinct pinned private archive. The custom recipe keeps all data-quality and physical guards; it is not a way to bypass integrity checks. Use the supplied pinned ResNet18 file `resnet18-f37072fd.pth` for `BACKBONE`.

Once the resolved plan and dataset admission are satisfactory, replace `--dry-run` with `--execute --explicit-go`, set `CUDA_VISIBLE_DEVICES=0`, and specify `--wall-s` and `--max-total-vram-mib` appropriate to your hardware (the reference 32 GiB cap is 28,672 MiB; do not copy it to a smaller card). Use separate GPU ownership and follow the existing guards. The verified Diffusion winner was a continuation, not a fresh 28K cosine run: initial12.5K → `cont_16k` → `tail_32k`, with a 28K EMA checkpoint selected by evaluation. For authoritative full-state continuation syntax, required checkpoint and saved config, see [Training and inference](TRAINING_AND_INFERENCE.md) and [Cloud training](CLOUD_TRAINING.md). Exact reference hyperparameters: [ACT adaptive JSON](../configs/act_adaptive_1792k_clean100.json), [Diffusion JSON](../configs/diffusion_clean100.json).

### Cosmos3-Edge (native, opt-in)

The current portable fresh recipe has passed actual CPU data/sampler/native meta-model checks, but a fresh GPU training run of that wrapper is not established. The verified reference training used a separately qualified segmented native resume chain. Use the native pinned package/module hashes, base and tokenizer revisions in [Cosmos rank32 recipe](COSMOS3_EDGE_RANK32.md) and [config](../configs/cosmos_rank32_clean100.json). The exact causal12 derivative has a supported data profile; other new exports need their own separately qualified recipe.

```bash
# DATA is the exact causal12 clean100, HUB is the Hugging Face hub cache.
# WAM, COSMOS_OUT and CPU_RECEIPT must be fresh output paths.
export CUDA_VISIBLE_DEVICES=""
"$TRAIN_PY" scripts/export_cosmos_training_contract.py --dataset "$DATA" --out "$WAM"
"$TRAIN_PY" scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" \
  --hub-cache "$HUB" --out "$COSMOS_OUT" --mode plan
"$TRAIN_PY" scripts/train_cosmos.py --data-profile causal12 --dataset "$DATA" \
  --hub-cache "$HUB" --out "$COSMOS_OUT" --mode cpu-preflight --cpu-receipt "$CPU_RECEIPT"
```

Only after independently reviewing the actual CPU receipt and live prerequisites, use `--mode execute --cpu-receipt "$CPU_RECEIPT" --cpu-receipt-sha "$CPU_SHA" --wall-s 28800 --explicit-go` (CUDA device 0). `CPU_SHA` must be the exact actual file digest. Read the rank32 runbook first. The portable continuous wrapper does not implement the separately proven cross-stage/cross-host exact resume path. The model and tokenizer are separate licensed downloads; the adapter separately saved native processor and normalization are mandatory for inference.

## 4. Evaluate before choosing a checkpoint

Use actual disjoint development seeds and the same scene/physics/cameras/action horizon. Select on development results before a final untouched test, not training loss alone. In the simulation environment (not training Python), preview the ACT or Diffusion evaluator:

```bash
# KIND is act or diffusion; CKPT is the actual selected native checkpoint directory.
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/eval_closed_loop.py --policy-type "$KIND" \
  --split dev8 --checkpoint-dir "$CKPT" --lerobot-python "$TRAIN_PY" \
  --execution-horizon 8 --num-envs 16 --output-dir "$NEW_EVAL" --plan-only
```

Supply the four independently licensed dual-asset path/manifest arguments in the [GPU runbooks](GPU_RUNBOOKS_N1.md) for actual simulation and use `--execute --explicit-go` only after review. For official ACT locked40, bind the real selection receipt, evidence root and digest as described in [Training and inference](TRAINING_AND_INFERENCE.md). Do not silently select from locked40. For Cosmos use the [portable qualification route](COSMOS3_PORTABLE_EVALUATION.md). Its native 12-anchor no-motion gate passed; standalone closed-loop finalization is not yet a verified new benchmark. The frozen reference remains in [reproducibility](REPRODUCIBILITY.md). Each new checkpoint must independently pass its own no-motion gate before motion. Preserve physical guards and actual metric definitions when comparing.
