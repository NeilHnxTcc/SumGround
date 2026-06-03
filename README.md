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

## Repository Layout

```text
.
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

The public README intentionally does not include unreleased anonymous-submission numbers. Please fill in the table below once the final paper metadata and checkpoint release are ready.

| Setting | Benchmark | Metric | Result |
| --- | --- | --- | --- |
| Zero-shot TG | Charades-STA | R@1, IoU=0.5 | TBD |
| Zero-shot TG | ActivityNet Captions | R@1, IoU=0.5 | TBD |
| Zero-shot TG | Ego4D NLQ | R@1, IoU=0.3 | TBD |
| Fine-tuned TG | Public TG benchmarks | Dataset metric | TBD |
| VideoQA with grounding | Long-video QA benchmarks | Accuracy | TBD |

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
