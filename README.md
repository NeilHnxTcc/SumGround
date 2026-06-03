# MemGround

Official code for **Query-oriented Chunk Memory in Large Vision-Language Models: Scaling RLVR to Long Video Temporal Grounding**.

MemGround is a reinforcement learning from verifiable rewards (RLVR) framework for long-video temporal grounding. It trains a large vision-language model to localize the temporal interval in a video that matches a natural-language query, while avoiding the prohibitive memory cost of keeping dense visual-token gradients for long videos.

This repository contains a cleaned release snapshot of the final training path, preprocessing utilities, temporal grounding evaluation, and video QA evaluation helpers. Large artifacts such as datasets, preprocessed tensors, logs, and checkpoints are intentionally excluded.

## Highlights

- **Query-oriented chunk memory.** Long videos are split into chunks and processed sequentially. Query-relevant visual evidence is compressed into compact chunk memories instead of retaining all dense video tokens.
- **Relevance-guided memory selection.** Before final localization, MemGround selects query-informative temporal regions so the model can focus on the likely evidence window.
- **Selective-Gradient Memory Optimization (SGMO).** For long-video RLVR, gradients through dense visual tokens are stopped to make training feasible, while visual-token gradients are preserved for short-video samples to keep query-oriented memory writing learnable.
- **Dual-task RLVR.** Training uses a chunk relevance reward to guide memory selection and a localization reward to optimize final temporal grounding.
- **Stage yes/no gating and anchor RL.** The released final method uses stage-level yes/no supervision, hybrid yes/no top-k anchor selection, anchor reward, grounding loss, and an out-of-window penalty.

![MemGround pipeline](assets/memground_pipeline.png)

## Repository Layout

```text
.
  assets/
    memground_pipeline.png         # pipeline figure cropped from the paper draft
  scripts/
    train_anchor_auto_wr.sh        # final MemGround training launcher
    preprocess_train.sh            # preprocessing for training datasets
    preprocess_eval.sh             # preprocessing for evaluation datasets
    eval_temporal_grounding.sh     # temporal grounding evaluation wrapper
    eval_vqa.sh                    # video QA evaluation wrapper
    zero3_offload.json             # DeepSpeed ZeRO-3 config
  src/open_r1/
    grpo_video_selective_grad_two_task_stage_gate_suffix_yesno_anchor_rl_auto_wr.py
    trainer/
      grpo_trainer_video_hnx_v6_selective_grad_two_task_stage_gate_suffix_yesno_anchor_rl_auto_wr.py
  hnx_code/                        # Qwen/Qwen2.5-VL patch helpers
  videomind/                       # hybrid dataset and temporal grounding adapters
  hnx_vqa/                         # TempCompass, MVBench, EgoSchema, VideoMME evaluation helpers
  docs/OPEN_SOURCE_CLEANUP_PLAN.md # retained/excluded file policy
```

## Installation

Install PyTorch and torchvision for your CUDA version first. Then install the project dependencies:

```bash
pip install -r requirements.txt
```

`flash-attn`, `deepspeed`, and `vllm` are environment-sensitive. If they fail to install from `requirements.txt`, install versions compatible with your CUDA, PyTorch, and cluster image.

The release was validated with the final training path on an 8-GPU node using Qwen2.5-VL-7B-Instruct and DeepSpeed ZeRO-3. Exact public environment pins will be updated after the release environment is frozen.

## Data

Datasets and preprocessed tensors are not committed. Please download each dataset from its official source and place it under `data/` following the adapter conventions.

For temporal-grounding annotations, we follow the data-preparation convention used by [UniTime](https://github.com/Lzq5/UniTime): each dataset can be converted into a JSON list whose items contain a query id, video id, query/window annotations, video duration, video path, and task mode. A minimal item is:

```json
[
  {
    "qid": 0,
    "id": "3MSZA",
    "annos": [
      {
        "query": "person turn a light on.",
        "window": [[24.3, 30.4]]
      }
    ],
    "duration": 30.96,
    "video_path": "./videos/3MSZA.mp4",
    "mode": "mr"
  }
]
```

UniTime also provides dataset-construction examples and optional preprocessed annotations; see its `Data Preparation` section for the canonical conversion workflow. MemGround's dataset adapters then map these annotations into the hybrid training/evaluation format used by this repository.

Typical training layout:

```text
data/
  didemo/
  queryd/
  hirest/
  coin/
  Momentor/
  ego4d/
  ego4d_naq/
  youcook2/
```

Typical evaluation layout:

```text
data/
  charades_sta/
  activitynet_captions/
  ego4d_nlq/
  tacos/
  qvhighlights/
```

Preprocessing creates `video_inputs.pt` and `video_kwargs.json` under dataset-specific preprocessed directories. These generated tensors are ignored by git.

For private or license-restricted datasets, this repository provides only code and path conventions. Users are responsible for obtaining data according to the corresponding dataset licenses.

The paper's hybrid training set uses the following sampling budgets:

| Dataset | Max Samples |
| --- | ---: |
| NaQ / `ego4d_naq` | 7,000 |
| DiDeMo | 8,000 |
| QuerYD | 5,000 |
| HiRest | 3,500 |
| COIN | 5,000 |
| Momentor | 7,000 |
| YouCook2 | 7,000 |

## Preprocessing

Training preprocessing:

```bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
bash scripts/preprocess_train.sh
```

Evaluation preprocessing:

```bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
OUTPUT_DIR=data/preprocessed/eval \
bash scripts/preprocess_eval.sh
```

The preprocessing script supports the datasets used by the final hybrid mixture. See `preprocess_dataset_tbptt.py` and `videomind/dataset/sub_classes/` for exact adapter paths.

## Training

Run the final MemGround training recipe:

```bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
NPROC_PER_NODE=8 \
OUTDIR=outputs/checkpoints/memground-qwen25vl-7b \
bash scripts/train_anchor_auto_wr.sh
```

The default hybrid training mixture is:

```text
ego4d_naq,didemo,queryd,hirest_grounding,coin,momentor,youcook2
```

Important default settings in the released launcher:

```text
summary_version=6
visual_compression=True
explicit_timestamps=True
enable_stage_yesno_gate=True
anchor_selection_strategy=hybrid_yesno_topk
anchor_reward_weight=0.1
grounding_loss_weight=1.0
keep_anchor_vision_tokens=True
short_moment_only=True
out_of_window_penalty_lambda=1.0
writing_min_frame=30
writing_max_frame=42
reading_frame=42
reading_max_frame=600
max_block=20
```

The wrapper uses `HYBRID_DATASETS`, `HYBRID_PER_DATASET_MAX_SAMPLES`, and `HYBRID_CACHE_PATH` environment variables if you want to customize the mixture or reuse a cached filtered dataset.

## Temporal Grounding Evaluation

```bash
MODEL_PATH=outputs/checkpoints/memground-qwen25vl-7b/checkpoint-XXXX \
GPU_LIST=0,1,2,3 \
PREPROCESSED_DATA_DIR=data/preprocessed/eval \
bash scripts/eval_temporal_grounding.sh
```

The temporal grounding evaluation utilities cover Charades-STA, ActivityNet Captions, Ego4D NLQ, TACoS, and QVHighlights through `evaluate.py` and `src/vllm_inference/`.

## Video QA Evaluation

```bash
MODEL_PATH=outputs/checkpoints/memground-qwen25vl-7b/checkpoint-XXXX \
GPU_LIST=0,1,2,3 \
bash scripts/eval_vqa.sh
```

The VQA helper scripts cover TempCompass, MVBench, EgoSchema, and VideoMME.

## Checkpoints

Checkpoints are not included in this repository. Model weights and release checkpoints will be provided separately when available.

## Results

The following numbers are from the provided manuscript draft.

### Temporal Grounding

Long-video benchmarks report `R1@0.3`, `R1@0.5`, and `mIoU`; short-video benchmarks report `R1@0.5`, `R1@0.7`, and `mIoU`.

| Method | Ego4D R1@.3 | Ego4D R1@.5 | Ego4D mIoU | TACoS R1@.3 | TACoS R1@.5 | TACoS mIoU | Charades R1@.5 | Charades R1@.7 | Charades mIoU | ANet R1@.5 | ANet R1@.7 | ANet mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UniTime | 14.67 | 7.38 | 10.18 | 50.06 | 31.54 | 33.38 | 59.09 | 31.88 | 52.19 | 22.77 | 14.14 | 27.31 |
| Time-R1 | 4.82 | 2.51 | 3.51 | 30.54 | 17.72 | 20.54 | 60.80 | 35.30 | 58.10 | 39.00 | 21.40 | 40.50 |
| TimeLens | 13.48 | 7.56 | 9.27 | 47.40 | 35.20 | 32.77 | 39.80 | 14.50 | 42.30 | 35.20 | 19.70 | 37.30 |
| Time-R1, retrained | 1.95 | 0.63 | 1.68 | 21.49 | 11.05 | 15.20 | 57.74 | 31.53 | 51.19 | 26.39 | 12.39 | 29.99 |
| TimeLens, retrained | 10.66 | 5.37 | 7.87 | 44.80 | 28.11 | 29.90 | 66.48 | 34.38 | 54.85 | 36.03 | 18.11 | 38.43 |
| **MemGround** | **16.61** | **10.25** | **12.25** | **53.56** | **39.27** | **37.18** | **66.75** | **39.54** | **56.31** | **34.48** | **19.03** | **37.66** |

### Video Understanding Preservation

| Method | MVBench | TempCompass | EgoSchema | VideoMME |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-VL | 67.4 | 69.0 | 65.0 | 50.3 |
| UniTime | 29.1 | 28.2 | 17.0 | 22.9 |
| Qwen2.5-VL | 66.4 | 71.6 | 65.6 | 51.6 |
| **MemGround** | **66.5** | **71.7** | **67.2** | **51.2** |

### Efficiency And Ablations

| Setting | Key Result |
| --- | --- |
| Ego4D-NLQ inference trade-off | MemGround processes 51,463 visual tokens with 3.98GB extra token memory and reaches 16.87 R1@0.3, 10.05 R1@0.5, 12.27 mIoU. |
| SGMO training | No-detach visual gradients causes OOM; SGMO reaches 37.18 mIoU on TACoS and 56.31 mIoU on Charades-STA. |
| 60-frame training memory | Full visual gradients use 68.82GB peak memory; detached visual gradients use 32.12GB. |

## Reproducibility Notes

- The repository is a source-only release. Data, checkpoints, hybrid caches, preprocessed tensors, logs, and experiment outputs are excluded by `.gitignore`.
- The final training path has been smoke-tested on an internal 8-GPU node through data-cache loading, model initialization, DeepSpeed/NCCL startup, and multiple training steps.
- For publication cleanup decisions, see `docs/OPEN_SOURCE_CLEANUP_PLAN.md`.

## Citation

The citation will be updated after the paper is public. For now:

```bibtex
@misc{memground2026,
  title  = {Query-oriented Chunk Memory in Large Vision-Language Models: Scaling RLVR to Long Video Temporal Grounding},
  author = {Anonymous},
  year   = {2026},
  note   = {ACL submission}
}
```

## Acknowledgements

This code builds on Time-R1/TimeZero-style GRPO training, Qwen2.5-VL, TRL, DeepSpeed, vLLM, and VideoMind-style dataset utilities. Third-party source headers and licenses are preserved where applicable.

## License

This repository follows the included `LICENSE.txt`. Please also respect the licenses of Qwen2.5-VL and all datasets used for training or evaluation.
