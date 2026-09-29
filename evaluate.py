import argparse
import json
import os
import re
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from src.vllm_inference.data import build_dataloader
from src.vllm_inference.vllm_infer import vllmWrapper
from sumground.prompts import TemporalGroundingPrompts
from transformers import AddedToken

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

from sumground.modeling.my_vllm_function import replace_execute_model
from sumground.modeling.stage_time_utils import build_gt_stage_indices


def get_args():
    parser = argparse.ArgumentParser(
        description="Evaluation for training-free video temporal grounding (Single GPU Version)"
    )
    parser.add_argument(
        "--datatype",
        default="tg",
        type=str,
        help="Specify the dataset.",
        choices=["tg", "mcq"],
    )
    parser.add_argument(
        "--model_base", type=str, default="../pretrained_models/Qwen2.5-VL-7B-Instruct"
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0", help="GPU device to use"
    )
    parser.add_argument(
        "--pipeline_parallel_size", type=int, default=1, help="GPU nodes"
    )
    parser.add_argument("--split", type=str, default="train", help="dataset type")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--curr_idx", type=int, default=0, help="数据分片")
    parser.add_argument("--total_idx", type=int, default=1, help="数据分片")
    parser.add_argument(
        "--total_pixels", type=int, default=3584 * 28 * 28, help="total_pixels"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=str,
        help="dataset names",
    )
    parser.add_argument(
        "--use_r1_thinking_prompt", action="store_true", help="On R1 SHOUD BE TRUE!"
    )
    parser.add_argument(
        "--use_vllm_inference", type=str, default='yes', help="Use vllm inference"
    )
    parser.add_argument("--prompt_type", type=str, default="r1", help="Prompt type")
    parser.add_argument("--use_nothink", type=str, default='yes', help="Use no think prompt")
    parser.add_argument(
        "--use_prepared_video",
        action="store_true",
        help="Use video cache in ./video_cache",
    )
    parser.add_argument("--video_first", type=str, default='no', help="Use video first")
    parser.add_argument("--visual_compression", type=str, default='no', help="Use visual compression")
    parser.add_argument("--explicit_timestamps", type=str, default='no', help="Use explicit timestamps")
    parser.add_argument("--summary_text", type=str, default='instrcution', help="Summary text")
    parser.add_argument("--summary_num", type=int, default=0, help="Summary num")
    parser.add_argument("--drop_the_summary_token", type=str, default='no', help="Drop the summary token")
    parser.add_argument("--use_new_summary_token", type=str, default='no', help="Use new summary token")
    parser.add_argument("--summary_special_token_repeat", type=int, default=0,
                        help="Repeat count for the registered <summary> special token when use_new_summary_token=yes.")
    parser.add_argument("--use_hard_ceil", type=str, default='no', help="Use hard ceil for video processing")
    parser.add_argument("--summary_interval_frame_num", type=int, default=0,
                        help="If > 0, dynamically compute summary_num = ceil(video_frame_num / summary_interval_frame_num) per sample. "
                             "Overrides --summary_num when set.")
    parser.add_argument("--prompt_split", type=str, default='no',
                        help="If 'yes', split prompt into Part1 (before video) and Part2 (after video). "
                             "Only effective when video_first=no.")
    parser.add_argument("--adaptive_frame_num", action="store_true",
                        help="If set, dynamically select summary_interval_frame_num based on video length: "
                             "short (F<=300) -> base//3, medium (300<F<=600) -> base//2, long (F>600) -> base. "
                             "base = summary_interval_frame_num if > 0, else 42.")
    parser.add_argument("--merge_lora", action="store_true",
                        help="If set, merge LoRA weights into base model after loading (faster inference, more memory)")
    parser.add_argument("--max_sample", type=int, default=-1,
                        help="If > 0, randomly subsample this many samples from the dataset for faster evaluation. -1 means use all samples.")
    parser.add_argument("--preprocessed_data_dir", type=str, default=None,
                        help="Directory containing preprocessed video data (.pt files). "
                             "When set, videos are loaded from {dir}/{split}/videos/{video_key}/ "
                             "instead of being processed at runtime. "
                             "Use run_preprocess_eval.sh to generate this data.")
    # ---- Stage-gate anchor inference (new) ----
    parser.add_argument("--enable_stage_yesno_gate", type=str, default='no',
                        help="If 'yes', enable anchor-stage-gate inference: model picks an anchor stage via "
                             "argmax((yes_logit - no_logit)) and opens a visible window of anchor_visible_stage_num "
                             "stages centered on the anchor. Requires the training variant that uses stage yes/no gating.")
    parser.add_argument("--stage_yesno_suffix_text", type=str,
                        default=" Is the video related to the event? Answer yes or no directly. <|im_end|>\n<|im_start|>assistant\n",
                        help="Per-stage suffix text inserted after each stage summary. Must match the training sh's "
                             "stage_yesno_suffix_text exactly.")
    parser.add_argument("--anchor_visible_stage_num", type=int, default=5,
                        help="Window size (number of visible stages) centered on the picked anchor stage.")
    parser.add_argument("--anchor_selection_strategy", type=str, default='centered',
                        choices=['centered', 'hybrid_yesno_topk'],
                        help="Strategy for choosing visible stages around the anchor. "
                             "'centered' (default, legacy): fixed-size window centered on argmax. "
                             "'hybrid_yesno_topk': expand from argmax to contiguous positive (yes-no>0) "
                             "neighbors (natural termination — no upper cap); fall back to the best "
                             "contiguous top-anchor_min_window block containing argmax when the "
                             "positive block is smaller than anchor_min_window.")
    parser.add_argument("--anchor_min_window", type=int, default=4,
                        help="Minimum visible-window size for hybrid_yesno_topk (fallback floor).")
    parser.add_argument("--enable_stage_yesno_debug", type=str, default='no',
                        help="If 'yes', print per-sample stage gate debug info (processor prompt, selected anchor, etc.).")
    # ---- Stage 2: frame-slice preprocessed video by stage1-exported visible intervals ----
    parser.add_argument("--visible_intervals_path", type=str, default=None,
                        help="Path to a visible_intervals.json file exported by "
                             "src/vllm_inference/export_visible_intervals.py. "
                             "When set, each sample's preprocessed video tensor is "
                             "temporally sliced to [t_start, t_end] before being "
                             "sent to the processor; a matching time_offset (seconds) "
                             "is passed to the processor so that displayed "
                             "timestamps remain in the ORIGINAL video coordinate "
                             "system. Stage 2 runs with enable_stage_yesno_gate=no.")
    parser.add_argument("--visible_stages_detail_path", type=str, default=None,
                        help="Path to visible_stages_detail.json exported by "
                             "export_visible_intervals.py. Contains per-stage type "
                             "annotations (anchor/positive/supplementary) and time "
                             "ranges. When set, stage2 uses per-stage inference with "
                             "vision KV cache control instead of simple frame-slice.")
    parser.add_argument("--stage2_vision_cache_mode", type=str, default='anchor_positive_only',
                        choices=['none', 'all', 'anchor_positive_only', 'fallback_anchor_only'],
                        help="Stage2 vision KV cache ablation mode: "
                             "'none' = discard all stages' vision KV; "
                             "'all' = retain all visible stages' vision KV; "
                             "'anchor_positive_only' = retain only anchor+positive stages' vision KV; "
                             "'fallback_anchor_only' = retain best-anchor vision KV only when "
                             "the contiguous anchor-positive window has size 1.")
    parser.add_argument("--keep_anchor_vision_tokens", type=str, default='no',
                        help="If 'yes', preserve KV cache from the best (highest yes/no confidence) "
                             "anchor vision stage during inference. Only works with transformers-based "
                             "inference (use_vllm_inference='no'). Requires model trained with "
                             "keep_anchor_vision_tokens=True and enable_stage_yesno_gate='yes'.")
    parser.add_argument("--short_moment_only", type=str, default='no',
                        help="Sub-option of keep_anchor_vision_tokens. If 'yes', only preserve the "
                             "best anchor vision KV when the positive (yes-no>0) window around the "
                             "best anchor has NOT expanded (size <= 1). For long moments with multiple "
                             "contiguous positive stages, vision tokens are skipped. "
                             "Requires keep_anchor_vision_tokens='yes'.")
    parser.add_argument("--keep_visible_vision_tokens", type=str, default='no',
                        help="If 'yes', preserve KV cache from ALL visible (kept) vision stages "
                             "during inference, not just the anchor. Supersedes keep_anchor_vision_tokens. "
                             "Only works with transformers-based inference and enable_stage_yesno_gate='yes'.")
    return parser.parse_args()


def _is_lora_checkpoint(model_path):
    """Check if the given path is a LoRA (PEFT) adapter checkpoint."""
    adapter_config_path = os.path.join(model_path, "adapter_config.json")
    return os.path.isfile(adapter_config_path)


def _load_lora_model(args):
    """Load base model + LoRA adapter from a PEFT checkpoint directory."""
    if not PEFT_AVAILABLE:
        raise ImportError(
            "peft is required to load LoRA checkpoints. "
            "Install it with: pip install peft"
        )

    adapter_path = args.model_base
    adapter_config_path = os.path.join(adapter_path, "adapter_config.json")

    # Read base_model_name_or_path from adapter_config.json
    with open(adapter_config_path, "r") as f:
        adapter_config = json.load(f)
    base_model_path = adapter_config.get("base_model_name_or_path")
    if not base_model_path:
        raise ValueError(
            f"adapter_config.json at {adapter_config_path} does not contain "
            "'base_model_name_or_path'. Cannot determine the base model."
        )

    print(f"[LoRA] Detected LoRA checkpoint at: {adapter_path}")
    print(f"[LoRA] Base model: {base_model_path}")

    # Load processor from the adapter checkpoint (it contains tokenizer files)
    processor = AutoProcessor.from_pretrained(adapter_path, use_fast=True)
    processor.tokenizer.padding_side = "left"

    if (args.datatype == "tg" or (args.datatype == "mcq" and args.split != "train")) and args.use_vllm_inference == 'yes':
        # vllm inference — pass base model path and adapter path
        # Override model_base to base model for vllm, store adapter for reference
        args.lora_adapter_path = adapter_path
        args.model_base = base_model_path
        model = vllmWrapper(args)
        print(f"[LoRA] Loaded via vllm with adapter")
    else:
        # transformers inference — load base model then apply adapter
        print(f"[LoRA] Loading base model from: {base_model_path}")
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            torch_dtype="auto",
            device_map=args.device,
            attn_implementation="flash_attention_2",
        )

        print(f"[LoRA] Loading LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(base_model, adapter_path)

        if getattr(args, 'merge_lora', False):
            print(f"[LoRA] Merging LoRA weights into base model...")
            model = model.merge_and_unload()
            print(f"[LoRA] Merge complete. Model is now a standard model.")

        model.eval()

    return model, processor


def build_model(args):
    # Auto-detect LoRA checkpoint
    if _is_lora_checkpoint(args.model_base):
        return _load_lora_model(args)

    # Standard full model loading
    processor = AutoProcessor.from_pretrained(args.model_base, use_fast=True)
    processor.tokenizer.padding_side = "left"

    if (args.datatype == "tg" or (args.datatype == "mcq" and args.split != "train")) and args.use_vllm_inference == 'yes':
        # vllm inference
        model = vllmWrapper(args)
    else:
        # transformers inference
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_base,
            torch_dtype="auto",
            device_map=args.device,
            attn_implementation="flash_attention_2",
        )
        model.eval()

    return model, processor


@torch.no_grad()
def inference(model, inputs):
    for key in inputs.keys():
        if not isinstance(inputs[key], torch.Tensor):
            continue
        inputs[key] = inputs[key].to(model.device)

    logits = model(**inputs).logits
    bsz, seq_len, _ = logits.shape
    if "attention_mask" in inputs:
        pred_token_indices = torch.sum(inputs["attention_mask"], dim=-1) - 1
    else:
        pred_token_indices = torch.full((bsz,), seq_len - 1, device=logits.device)

    pred_token_logits = logits[
        torch.arange(bsz, device=logits.device), pred_token_indices, :
    ]

    return pred_token_logits


def extract_answer(output_string, datatype):
    if datatype == "tg":
        matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", output_string)
        if not matches:
            answer_match = re.search(r"<answer>(.*?)</answer>", output_string)
            if answer_match:
                answer_content = answer_match.group(1).strip()
                answer_matches = re.findall(
                    r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", answer_content
                )
                if answer_matches:
                    last_match = answer_matches[-1]
                    return [float(last_match[0]), float(last_match[2])]
            return [None, None]

        last_match = matches[-1]
        start_time_str = last_match[0]
        end_time_str = last_match[2]

        try:
            start_time = float(start_time_str)
            end_time = float(end_time_str)
            return [start_time, end_time]
        except ValueError:
            return [None, None]

    if datatype == "mcq":
        matches = re.findall(r"\(([A-Z])\)", output_string)
        if matches:
            return ord(matches[-1]) - ord("A")
        return None


@torch.no_grad()
def calc_prob(logits, options_token_ids):
    bsz = logits.shape[0]
    probs = []
    for i in range(bsz):
        logit = logits[i, options_token_ids]
        probs.append(F.softmax(logit, dim=1))
    return probs

@torch.no_grad()
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(
        args.output_dir, f"{args.datatype}_{args.curr_idx}_{args.total_idx}.jsonl"
    )
    if os.path.exists(output_file):
        os.remove(output_file)
        print(f"output_file {output_file} already exists, remove it")

    # Use v6 version when summary_num > 0 OR summary_interval_frame_num > 0 OR adaptive_frame_num (dynamic summary)
    use_v6 = args.summary_num > 0 or args.summary_interval_frame_num > 0 or args.adaptive_frame_num
    use_stage_yesno_gate = args.enable_stage_yesno_gate == 'yes'
    if not use_v6:
        from sumground.modeling.my_qwen_function import replace_sample
        from sumground.modeling.my_timelabel_function import replace_timelabel
    else:
        if use_stage_yesno_gate or args.visible_stages_detail_path is not None:
            # Anchor-stage-gate inference OR stage2 per-stage vision KV cache control:
            # reuse the RL training variant's _sample (it does greedy argmax over
            # (yes_logit - no_logit) when stage_gt_labels=None and
            # enable_stage_gate_sampling=False — exactly what eval needs).
            # Stage2 with visible_stages_detail also needs the per-stage prefill
            # machinery from this variant.
            from sumground.modeling.my_qwen_function_v6_stage_gate_suffix_yesno_anchor_rl import (
                replace_sample_k_stage_parallel as replace_sample,
            )
            from sumground.modeling.my_timelabel_function_v6_offset_stage_gate_suffix_yesno import replace_timelabel
        else:
            from sumground.modeling.my_qwen_function_v6 import replace_sample
            from sumground.modeling.my_timelabel_function_v6_offset import replace_timelabel

    visual_compression = args.visual_compression == 'yes'
    if visual_compression or use_v6:
        assert args.use_vllm_inference != 'yes'
        replace_sample()
        print(f"replace_sample() is called (visual_compression={visual_compression}, use_v6={use_v6})")

    explicit_timestamps = args.explicit_timestamps == 'yes'
    if explicit_timestamps:
        assert args.use_vllm_inference != 'yes'
        replace_timelabel()
        print(f"explicit_timestamps is enabled, replace_timelabel() is called")


    already_finished = set([])
    f = open(output_file, "a+")
    skip_log_file = os.path.join(args.output_dir, f"skipped_samples_{args.curr_idx}_{args.total_idx}.jsonl")
    try:
        with open(output_file, "r") as g:
            for line in g:
                old_data = json.loads(line)
                already_finished.add(old_data["qid"])
    except Exception as e:
        print(e)




    model, processor = build_model(args)

    # ---- Stage-gate anchor inference: precompute yes/no/suffix token ids ----
    stage_yes_token_id = None
    stage_no_token_id = None
    stage_suffix_token_ids = None
    if use_stage_yesno_gate:
        _tok = processor.tokenizer
        _yes_ids = _tok.encode(" Yes", add_special_tokens=False)
        _no_ids  = _tok.encode(" No",  add_special_tokens=False)
        if len(_yes_ids) != 1 or len(_no_ids) != 1:
            raise ValueError(
                f"Expected single-token encodings for leading-space ' Yes'/' No', "
                f"got yes_ids={_yes_ids}, no_ids={_no_ids}"
            )
        stage_yes_token_id = int(_yes_ids[0])
        stage_no_token_id = int(_no_ids[0])
        stage_suffix_token_ids = _tok.encode(args.stage_yesno_suffix_text, add_special_tokens=False)
        print(f"[STAGE-GATE] yes_token_id={stage_yes_token_id}, no_token_id={stage_no_token_id}")
        print(f"[STAGE-GATE] suffix_token_ids={stage_suffix_token_ids}")
        print(f"[STAGE-GATE] anchor_visible_stage_num={args.anchor_visible_stage_num}")

    summary_special_token_id = None
    if args.use_new_summary_token == 'yes':
        if args.summary_special_token_repeat <= 0:
            raise ValueError("summary_special_token_repeat must be positive when use_new_summary_token=yes")
        num_added = processor.tokenizer.add_special_tokens({
            "additional_special_tokens": [AddedToken("<summary>", special=True, normalized=False)]
        })
        if num_added > 0:
            model.resize_token_embeddings(len(processor.tokenizer))
        summary_special_token_id = int(processor.tokenizer.convert_tokens_to_ids("<summary>"))
        args.summary_text = "<summary>" * args.summary_special_token_repeat
        print("use_new_summary_token is enabled, add_special_tokens() is called")
        print(f"summary_token_id: {summary_special_token_id}; repeat={args.summary_special_token_repeat}")

    def build_summary_token_ids(summary_text):
        if args.use_new_summary_token == 'yes':
            return [summary_special_token_id] * args.summary_special_token_repeat
        return processor.tokenizer.encode(summary_text, add_special_tokens=False)

    if args.datatype == "mcq":
        # For MCQ tasks, the full prompt (question + options + instructions) is
        # pre-embedded in itm["sentence"] by load_tempcompass / load_mvbench etc.
        # Using "[EVENT]" as a passthrough ensures _preprocess emits that text
        # unchanged, instead of wrapping it in a TG time-localisation template.
        QUESTION_TEMPLATE = "[EVENT]"
    elif args.use_nothink == 'yes':
        QUESTION_TEMPLATE = TemporalGroundingPrompts.TEMPLATE_STAGE1
    else:
        QUESTION_TEMPLATE = TemporalGroundingPrompts.TEMPLATE_STAGE2
    print("QUESTION_TEMPLATE:", QUESTION_TEMPLATE)
    # Determine if we should use huggingface format based on model type
    use_vllm = (args.datatype == "tg" or (args.datatype == "mcq" and args.split != "train")) and args.use_vllm_inference == 'yes'
    video_first = args.video_first == 'yes'

    # ---- Stage 2: load visible_intervals.json if provided ----
    visible_intervals_dict = None
    if args.visible_intervals_path is not None:
        if not os.path.isfile(args.visible_intervals_path):
            raise FileNotFoundError(
                f"--visible_intervals_path not found: {args.visible_intervals_path}"
            )
        with open(args.visible_intervals_path, "r") as _vf:
            visible_intervals_dict = json.load(_vf)
        print(f"[STAGE2] Loaded {len(visible_intervals_dict)} visible intervals "
              f"from {args.visible_intervals_path}")
        # Stage 2 must NOT run anchor gate (it would re-build stages over the
        # already-cropped video, which is not what we want).
        if use_stage_yesno_gate:
            raise ValueError(
                "--visible_intervals_path and --enable_stage_yesno_gate=yes are "
                "mutually exclusive: stage 2 (cropped grounding) runs with gate=no."
            )

    # ---- Stage 2: load visible_stages_detail.json if provided ----
    visible_stages_detail_dict = None
    stage2_vision_cache_mode = getattr(args, 'stage2_vision_cache_mode', 'anchor_positive_only')
    if args.visible_stages_detail_path is not None:
        if not os.path.isfile(args.visible_stages_detail_path):
            raise FileNotFoundError(
                f"--visible_stages_detail_path not found: {args.visible_stages_detail_path}"
            )
        with open(args.visible_stages_detail_path, "r") as _vf:
            visible_stages_detail_dict = json.load(_vf)
        print(f"[STAGE2] Loaded {len(visible_stages_detail_dict)} stage details "
              f"from {args.visible_stages_detail_path}")
        print(f"[STAGE2] Vision cache mode: {stage2_vision_cache_mode}")

    dataloader_args = {
        "batch_size": args.batch_size,
        "already_finished": already_finished,
        "curr_idx": args.curr_idx,
        "total_idx": args.total_idx,
        "split": args.split,
        "num_workers": min(8, args.batch_size),
        "dataset_names": args.datasets,
        "use_prepared_video": args.use_prepared_video,
        "total_pixels": args.total_pixels,
        "use_r1_thinking_prompt": args.use_r1_thinking_prompt,
        "prompt_type": args.prompt_type,
        "prompt": QUESTION_TEMPLATE,
        "use_huggingface": not use_vllm,  # Use huggingface format when not using vllm
        "video_first": video_first,
        "summary_text": args.summary_text,
        "summary_num": args.summary_num,
        "summary_interval_frame_num": args.summary_interval_frame_num,
        "adaptive_frame_num": args.adaptive_frame_num,
        "sys_prompt": "You are a video analysis expert.",
        "use_hard_ceil": args.use_hard_ceil == 'yes',
        "skip_log_path": skip_log_file,
        "max_sample": args.max_sample,
        "preprocessed_data_dir": args.preprocessed_data_dir,
        "summary_suffix_text": (args.stage_yesno_suffix_text if use_stage_yesno_gate else None),
        "enable_stage_yesno_debug": (args.enable_stage_yesno_debug == 'yes'),
        "visible_intervals": visible_intervals_dict,
        "visible_stages_detail": visible_stages_detail_dict,
        "prompt_split": args.prompt_split == 'yes',
    }

    dataloader = build_dataloader(processor, args.datatype, **dataloader_args)

    program_start_time = time.perf_counter()

    skipped_count = 0
    for batch_itm in tqdm(dataloader):
        if batch_itm is None:
            skipped_count += 1
            continue
        try:
            if args.datatype == "tg":
                # Handle different input formats for vllm vs transformers
                if use_vllm:
                    # vllm expects a dict with raw_prompt_ids, multi_modal_data, mm_processor_kwargs
                    generate_inputs = batch_itm["inputs"]
                else:
                    # transformers expects keyword arguments, so unpack the dict
                    generate_inputs = batch_itm["inputs"]
                    # Move inputs to device
                    for key in generate_inputs.keys():
                        if isinstance(generate_inputs[key], torch.Tensor):
                            generate_inputs[key] = generate_inputs[key].to(model.device)
                summary_texts = batch_itm['summary_text']
                summarize_token_ids = []
                for summary_text in summary_texts:
                    summarize_token_ids.append(build_summary_token_ids(summary_text))
                if use_vllm:
                    output_texts = model.generate(
                        generate_inputs,
                        max_new_tokens=args.max_new_tokens,
                    )
                else:
                    if not use_v6:
                        output_texts = model.generate(
                            **generate_inputs,
                            max_new_tokens=args.max_new_tokens,
                        )
                    else:
                        v6_gen_kwargs = dict(
                            max_new_tokens=args.max_new_tokens,
                            summary_token_ids=summarize_token_ids,
                            video_token_id=processor.tokenizer.encode(processor.video_token, add_special_tokens=False)[0],
                            drop_the_summary_token=args.drop_the_summary_token == 'yes',
                        )
                        if use_stage_yesno_gate:
                            # Map CLI anchor_selection_strategy → RL _sample kwargs.
                            # - "centered" (default, legacy): fixed window == anchor_visible_stage_num
                            # - "hybrid_yesno_topk": min=anchor_min_window; NO max cap (natural
                            #   termination at first non-positive neighbor). max_candidate_stage is
                            #   passed as a large dummy (>= any conceivable stage_count) so the
                            #   internal clamp doesn't override min_window.
                            if args.anchor_selection_strategy == 'hybrid_yesno_topk':
                                _min_cand = int(args.anchor_min_window)
                                _max_cand = 10000  # effectively unbounded; hybrid branch ignores it
                            else:
                                _min_cand = int(args.anchor_visible_stage_num)
                                _max_cand = int(args.anchor_visible_stage_num)
                            v6_gen_kwargs.update(dict(
                                suffix_token_ids=stage_suffix_token_ids,
                                enable_stage_yesno_gate=True,
                                yes_token_id=stage_yes_token_id,
                                no_token_id=stage_no_token_id,
                                min_candidate_stage=_min_cand,
                                max_candidate_stage=_max_cand,
                                stage_gt_labels=None,
                                enable_stage_gate_sampling=False,
                                stage_gate_sample_temperature=1.0,
                                enable_stage_yesno_debug=(args.enable_stage_yesno_debug == 'yes'),
                                anchor_selection_strategy=args.anchor_selection_strategy,
                                keep_anchor_vision_tokens=(args.keep_anchor_vision_tokens == 'yes'),
                                short_moment_only=(args.short_moment_only == 'yes'),
                                keep_visible_vision_tokens=(args.keep_visible_vision_tokens == 'yes'),
                            ))
                        # ---- Stage2 per-stage inference with vision KV cache control ----
                        if visible_stages_detail_dict is not None:
                            # Get per-sample stage detail from the batch qids
                            batch_qids = batch_itm.get("qid", [])
                            per_sample_stage_details = []
                            for qid_val in batch_qids:
                                key = str(qid_val)
                                per_sample_stage_details.append(
                                    visible_stages_detail_dict.get(key, None)
                                )
                            v6_gen_kwargs.update(dict(
                                stage2_per_sample_detail=per_sample_stage_details,
                                stage2_vision_cache_mode=stage2_vision_cache_mode,
                            ))
                        output_texts = model.generate(
                            **generate_inputs,
                            **v6_gen_kwargs,
                        )
                    # Decode the generated token ids to text
                    output_texts = processor.batch_decode(output_texts, skip_special_tokens=True)
                    # print(f"output_texts: {output_texts}")
                    # import pdb; pdb.set_trace()
                targets = batch_itm["timestamps"]

                # ---- Collect anchor stage selection traces (only when gate enabled) ----
                anchor_traces = None
                if use_stage_yesno_gate:
                    anchor_traces = getattr(model, "_last_rollout_gate_traces", None)

                for i in range(len(targets)):
                    pred = extract_answer(output_texts[i], args.datatype)
                    # Convert numpy types to native Python types for JSON serialization
                    qid_val = batch_itm["qid"][i]
                    if hasattr(qid_val, 'item'):
                        qid_val = qid_val.item()
                    elif hasattr(qid_val, 'tolist'):
                        qid_val = qid_val.tolist()
                    target_val = targets[i]
                    if hasattr(target_val, 'tolist'):
                        target_val = target_val.tolist()
                    else:
                        target_val = list(target_val)

                    # ---- Per-sample anchor stage stats ----
                    anchor_stats = None
                    if use_stage_yesno_gate and anchor_traces is not None and i < len(anchor_traces):
                        try:
                            trace = anchor_traces[i]
                            vg_thw = generate_inputs.get("video_grid_thw", None)
                            sp_grid = generate_inputs.get("second_per_grid_ts", None)
                            if vg_thw is not None and sp_grid is not None:
                                num_segments = int(vg_thw[i, 0].item())
                                if hasattr(sp_grid, "__len__") and len(sp_grid) > i:
                                    _sp = sp_grid[i]
                                    second_per_grid_t = float(_sp.item()) if hasattr(_sp, 'item') else float(_sp)
                                else:
                                    second_per_grid_t = 1.0
                                summary_num_i = int(batch_itm["summary_num"][i])
                                gt_stages, stage_infos = build_gt_stage_indices(
                                    num_segments=num_segments,
                                    summary_num=summary_num_i,
                                    second_per_grid_t=second_per_grid_t,
                                    solution=target_val,
                                    time_offset=0.0,  # eval has no crop offset
                                )
                                selected_anchor = int(trace.get("anchor_stage_idx", -1))
                                visible_stages = [int(x) for x in trace.get("visible_stage_indices", [])]
                                candidate_stages = [int(info["stage_idx"]) for info in stage_infos if info["gate_enabled"]]
                                gt_set = set(gt_stages)
                                visible_set = set(visible_stages)

                                # ---- Per-stage yes/no logits from the RL _sample trace ----
                                yes_logits_list = [float(x) for x in trace.get("yes_logits", [])]
                                no_logits_list = [float(x) for x in trace.get("no_logits", [])]
                                trace_stage_indices = [int(x) for x in trace.get("stage_indices", [])]
                                yes_minus_no = None
                                softmax_yes_minus_no = None
                                anchor_prob = None
                                anchor_margin = None
                                top2_anchor_idx = None
                                if len(yes_logits_list) > 0 and len(yes_logits_list) == len(no_logits_list):
                                    import math as _math
                                    diffs = [y - n for y, n in zip(yes_logits_list, no_logits_list)]
                                    yes_minus_no = diffs
                                    # Softmax over (yes - no) — this is what argmax operates on.
                                    _m = max(diffs)
                                    _exps = [_math.exp(d - _m) for d in diffs]
                                    _z = sum(_exps)
                                    if _z > 0:
                                        probs = [e / _z for e in _exps]
                                        softmax_yes_minus_no = probs
                                        # Anchor's own softmax probability
                                        if 0 <= selected_anchor < len(probs):
                                            # selected_anchor is the global stage idx; trace_stage_indices
                                            # is the list of gated stage indices in order. Find the
                                            # position of selected_anchor within trace_stage_indices.
                                            try:
                                                pos = trace_stage_indices.index(selected_anchor)
                                                anchor_prob = float(probs[pos])
                                                # Top-2 margin: selected - 2nd highest
                                                sorted_probs = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)
                                                if len(sorted_probs) >= 2:
                                                    top1_pos, top1_p = sorted_probs[0]
                                                    top2_pos, top2_p = sorted_probs[1]
                                                    if top1_pos == pos:
                                                        anchor_margin = float(top1_p - top2_p)
                                                        top2_anchor_idx = int(trace_stage_indices[top2_pos])
                                                    else:
                                                        # selected anchor wasn't argmax (shouldn't happen
                                                        # under argmax mode, but stay defensive)
                                                        anchor_margin = float(probs[pos] - top1_p)
                                                        top2_anchor_idx = int(trace_stage_indices[top1_pos])
                                            except ValueError:
                                                pass

                                anchor_stats = {
                                    "num_stages": len(stage_infos),
                                    "num_candidate_stages": len(candidate_stages),
                                    "summary_num": summary_num_i,
                                    "gt_stages": gt_stages,
                                    "gt_in_tail_only": (len(gt_stages) == 0 and len(candidate_stages) > 0),
                                    "selected_anchor_stage": selected_anchor,
                                    "visible_stages": visible_stages,
                                    "anchor_in_gt": (selected_anchor in gt_set),
                                    "visible_has_gt": (len(visible_set & gt_set) > 0),
                                    "visible_covers_gt": (len(gt_set) > 0 and gt_set.issubset(visible_set)),
                                    "fallback_used": bool(trace.get("fallback_used", False)),
                                    "stage_time_ranges": [
                                        [float(info["time_range"][0]), float(info["time_range"][1])]
                                        for info in stage_infos
                                    ],
                                    # Raw per-candidate-stage yes/no signals (aligned with
                                    # trace_stage_indices order; use stage_indices_for_logits
                                    # to map back to global stage indices).
                                    "stage_indices_for_logits": trace_stage_indices,
                                    "yes_logits": yes_logits_list,
                                    "no_logits": no_logits_list,
                                    "yes_minus_no": yes_minus_no,
                                    "softmax_yes_minus_no": softmax_yes_minus_no,
                                    # Derived anchor-confidence diagnostics.
                                    "anchor_prob": anchor_prob,
                                    "anchor_margin": anchor_margin,
                                    "top2_anchor_stage": top2_anchor_idx,
                                }
                        except Exception as _e:
                            print(f"[ANCHOR-STATS] failed to compute stats for qid={qid_val}: {_e}")
                            anchor_stats = None

                    f.write(
                        json.dumps(
                            {
                                "qid": qid_val,
                                "pred": pred,
                                "target": target_val,
                                "duration": (
                                    None
                                    if "duration" not in batch_itm
                                    else float(batch_itm["duration"][i])
                                ),
                                "output_text": output_texts[i],
                                "anchor_stats": anchor_stats,
                            }
                        )
                        + "\n"
                    )
                    f.flush()
            elif args.datatype == "mcq" and args.split != "train":
                # Handle different input formats for vllm vs transformers
                if use_vllm:
                    generate_inputs = batch_itm["inputs"]
                    output_texts = model.generate(
                        generate_inputs,
                        max_new_tokens=args.max_new_tokens,
                        answer_prompt=dataloader.dataset.answer_prompt,
                    )
                else:
                    generate_inputs = batch_itm["inputs"]
                    # Move inputs to device
                    for key in generate_inputs.keys():
                        if isinstance(generate_inputs[key], torch.Tensor):
                            generate_inputs[key] = generate_inputs[key].to(model.device)
                    if use_v6:
                        # v6 stage gate _sample requires extra kwargs
                        summary_texts_mcq = batch_itm.get('summary_text', [''])
                        summarize_token_ids_mcq = []
                        for st in summary_texts_mcq:
                            summarize_token_ids_mcq.append(build_summary_token_ids(st))
                        mcq_v6_kwargs = dict(
                            max_new_tokens=args.max_new_tokens,
                            summary_token_ids=summarize_token_ids_mcq,
                            video_token_id=processor.tokenizer.encode(processor.video_token, add_special_tokens=False)[0],
                            drop_the_summary_token=args.drop_the_summary_token == 'yes',
                        )
                        if use_stage_yesno_gate:
                            if args.anchor_selection_strategy == 'hybrid_yesno_topk':
                                _min_cand_mcq = int(args.anchor_min_window)
                                _max_cand_mcq = 10000
                            else:
                                _min_cand_mcq = int(args.anchor_visible_stage_num)
                                _max_cand_mcq = int(args.anchor_visible_stage_num)
                            mcq_v6_kwargs.update(dict(
                                suffix_token_ids=stage_suffix_token_ids,
                                enable_stage_yesno_gate=True,
                                yes_token_id=stage_yes_token_id,
                                no_token_id=stage_no_token_id,
                                min_candidate_stage=_min_cand_mcq,
                                max_candidate_stage=_max_cand_mcq,
                                keep_anchor_vision_tokens=(args.keep_anchor_vision_tokens == 'yes'),
                                short_moment_only=(args.short_moment_only == 'yes'),
                                keep_visible_vision_tokens=(args.keep_visible_vision_tokens == 'yes'),
                            ))
                        output_texts = model.generate(
                            **generate_inputs,
                            **mcq_v6_kwargs,
                        )
                    else:
                        output_texts = model.generate(
                            **generate_inputs,
                            max_new_tokens=args.max_new_tokens,
                        )
                    # Decode the generated token ids to text
                    output_texts = processor.batch_decode(output_texts, skip_special_tokens=True)
                targets = batch_itm["answer"]

                for i in range(len(targets)):
                    pred = extract_answer(output_texts[i], args.datatype)
                    dur_val = batch_itm.get("duration", [None] * len(targets))[i]
                    f.write(
                        json.dumps(
                            {
                                "qid": batch_itm["qid"][i],
                                "pred": pred,
                                "target": targets[i],
                                "duration": float(dur_val) if dur_val is not None else None,
                                "output_text": output_texts[i],
                            }
                        )
                        + "\n"
                    )
                    f.flush()
            else:
                logits = inference(model, batch_itm["inputs"])
                options_token_ids = [
                    [processor.tokenizer.vocab[word] for word in word_list]
                    for word_list in batch_itm["options"]
                ]
                probs = calc_prob(logits, options_token_ids)

                for i in range(len(logits)):
                    # Convert numpy types to native Python types for JSON serialization
                    qid_val = batch_itm["qid"][i]
                    if hasattr(qid_val, 'item'):
                        qid_val = qid_val.item()
                    elif hasattr(qid_val, 'tolist'):
                        qid_val = qid_val.tolist()
                    answer_val = batch_itm["answer"][i]
                    if hasattr(answer_val, 'tolist'):
                        answer_val = answer_val.tolist()
                    elif hasattr(answer_val, 'item'):
                        answer_val = answer_val.item()
                    f.write(
                        json.dumps(
                            {
                                "qid": qid_val,
                                "pred": probs[i].argmax().item(),
                                "target": answer_val,
                                "duration": (
                                    None
                                    if "duration" not in batch_itm
                                    else float(batch_itm["duration"][i])
                                ),
                                "probs": probs[i].cpu().tolist(),
                            }
                        )
                        + "\n"
                    )
                    f.flush()
        except Exception as e:
            skipped_count += 1
            qids = batch_itm.get("qid", ["unknown"])
            import traceback
            print(f"\n[WARNING] Error processing sample (qid={qids}), skipping. "
                  f"Total skipped so far: {skipped_count}. Error: {e}")
            traceback.print_exc()
            continue

    # --- END TOTAL TIME & CALCULATIONS ---
    program_end_time = time.perf_counter()
    total_program_duration = program_end_time - program_start_time

    print("\n--- Timing Summary ---")
    print(f"Total program execution time: {total_program_duration:.2f} seconds")
    if skipped_count > 0:
        print(f"Total skipped samples due to errors: {skipped_count}")
        print(f"Skipped samples logged to: {skip_log_file}")

    output_filename = f"{args.output_dir}/timing_summary_vllm.txt"

    with open(output_filename, "w", encoding="utf-8") as f:
        f.write("\n--- Timing Summary ---\n")
        f.write(f"Total program execution time: {total_program_duration:.2f} seconds\n")
        if skipped_count > 0:
            f.write(f"Total skipped samples due to errors: {skipped_count}\n")
        f.write("Another line of summary using write.\n")


if __name__ == "__main__":
    from src.vllm_inference.utils import monkey_patch

    monkey_patch()
    args = get_args()
    print("args:", args)
    if "mvbench" in args.datasets \
        or "videomme" in args.datasets \
        or "tempcompass" in args.datasets:
        args.datatype = "mcq"
    elif (
        "tvgbench" in args.datasets \
        or "tvgbench_filter" in args.datasets \
        or "charades" in args.datasets \
        or "activitynet" in args.datasets \
        or "timelens_activitynet" in args.datasets \
        or "timelens_charades" in args.datasets \
        or "qvhighlights_timelens" in args.datasets \
        or "activitynet_captions" in args.datasets \
        or "charades_sta" in args.datasets \
        or "ego4d_nlq" in args.datasets \
        or "tacos" in args.datasets \
        or "qvhighlights" in args.datasets \
    ):
        args.datatype = "tg"
    else:
        raise ValueError("Unsupported dataset type. Please check your datasets.")
    main(args)
