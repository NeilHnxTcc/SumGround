"""
MVBench multi-choice QA evaluation (baseline inference).

Mirrors eval_tempcompass.py exactly — same model loading, same prompt style,
same answer extraction, same shard/resume logic.

Usage (from project root):
    # Single GPU
    python -m sumground.evaluation.vqa.eval_mvbench \
        --model_path <ckpt_or_base_model> \
        --output_dir sumground/evaluation/vqa/results/mvbench/<run_name> \
        [--device cuda:0] [--max_new_tokens 256]

    # Multi-GPU (run in parallel, each takes a shard)
    for i in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$i python -m sumground.evaluation.vqa.eval_mvbench \
            --model_path <ckpt> --output_dir <dir> \
            --curr_idx $i --total_idx 8 &
    done && wait
"""

import argparse
import json
import os
import re
import sys

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


# ── Task → video sub-directory mapping ───────────────────────────────────────
# Each task's JSON has a "video" field whose filename lives inside one of the
# extracted zip sub-directories under <data_root>/video/.
# Determined by inspecting the actual extracted paths.
TASK_VIDEO_DIR = {
    "action_antonym":           "ssv2_video",
    "action_count":             "perception/videos",
    "action_localization":      "sta/sta_video",
    "action_prediction":        "star/Charades_v1_480",
    "action_sequence":          "star/Charades_v1_480",
    "character_order":          "perception/videos",
    "counterfactual_inference": "clevrer/video_validation",
    "egocentric_navigation":    "vlnqa",
    "episodic_reasoning":       "tvqa/frames_fps3_hq",   # frame directories
    "fine_grained_action":      "Moments_in_Time_Raw/videos",
    "fine_grained_pose":        None,                    # NTU RGB+D — needs manual download
    "moving_attribute":         "clevrer/video_validation",
    "moving_count":             "clevrer/video_validation",
    "moving_direction":         "clevrer/video_validation",
    "object_existence":         "clevrer/video_validation",
    "object_interaction":       "star/Charades_v1_480",
    "object_shuffle":           "perception/videos",
    "scene_transition":         "scene_qa/video",
    "state_change":             "perception/videos",
    "unexpected_action":        "FunQA_test/test",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_mvbench(data_root="./dataset/mvbench"):
    """Load all 20 MVBench tasks.  Returns list of sample dicts."""
    json_dir = os.path.join(data_root, "json")
    video_dir = os.path.join(data_root, "video")

    samples = []
    for task, subdir in TASK_VIDEO_DIR.items():
        json_path = os.path.join(json_dir, f"{task}.json")
        if not os.path.exists(json_path):
            print(f"[WARN] JSON not found: {json_path}")
            continue
        if subdir is None:
            print(f"[SKIP] {task}: video data not available (NTU RGB+D requires manual download)")
            continue

        data = json.load(open(json_path))
        for idx, itm in enumerate(data):
            video_name = itm["video"]
            video_path = os.path.join(video_dir, subdir, video_name)

            # episodic_reasoning videos are frame directories (no extension)
            if not os.path.exists(video_path):
                # Try without sub-path components in video_name (some tasks use relative paths)
                alt = os.path.join(video_dir, subdir, os.path.basename(video_name))
                if os.path.exists(alt):
                    video_path = alt
                else:
                    # Skip missing videos silently (logged in score output)
                    video_path = video_path  # keep original path; inference will error-skip it

            # Handle frame directories (e.g. episodic_reasoning): collect frame image paths
            is_frame_dir = os.path.isdir(video_path)
            video_value = video_path
            video_fps = None
            if is_frame_dir:
                frames = sorted(
                    f for f in os.listdir(video_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                )
                if frames:
                    src_fps = itm.get("fps", 3)  # source fps from annotation
                    target_fps = 2  # target sampling fps (consistent with video processing)
                    # Subsample frames: keep every (src_fps/target_fps)-th frame
                    step = max(1, round(src_fps / target_fps))
                    sampled = frames[::step]
                    # Ensure at least 4 frames and even count (FRAME_FACTOR=2)
                    if len(sampled) < 4:
                        sampled = frames[:4] if len(frames) >= 4 else frames
                    if len(sampled) % 2 != 0:
                        sampled = sampled[:-1] if len(sampled) > 4 else sampled + [sampled[-1]]
                    video_value = [os.path.join(video_path, f) for f in sampled]
                    video_fps = target_fps
                else:
                    video_value = video_path  # will error-skip

            candidates = itm["candidates"]
            answer_text = itm["answer"]
            # answer index (0-based)
            try:
                answer_idx = candidates.index(answer_text)
            except ValueError:
                answer_idx = 0  # fallback

            samples.append({
                "video": video_value,
                "question": itm["question"],
                "candidates": candidates,
                "answer": answer_idx,           # int index
                "answer_text": answer_text,     # original text
                "task": task,
                "qid": f"mvbench|{task}|{idx}",
                "video_fps": video_fps,         # source fps for frame dirs
            })
    return samples


# ── Model loading (identical to eval_tempcompass.py) ─────────────────────────

def _is_lora(path):
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def build_model(model_path, device="cuda:0"):
    if _is_lora(model_path):
        assert PEFT_AVAILABLE, "peft not installed; cannot load LoRA checkpoint"
        import json as _json
        base_path = _json.load(open(os.path.join(model_path, "adapter_config.json")))["base_model_name_or_path"]
        processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        processor.tokenizer.padding_side = "left"
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_path, torch_dtype="auto", device_map=device,
            attn_implementation="flash_attention_2",
        )
        model = PeftModel.from_pretrained(base, model_path)
        model.eval()
        return model, processor

    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype="auto", device_map=device,
        attn_implementation="flash_attention_2",
    )
    model.eval()
    return model, processor


# ── Prompt construction ───────────────────────────────────────────────────────

MCQ_PROMPT = (
    "Carefully watch the video and pay attention to the cause and sequence of "
    "events, the detail and movement of objects and the action and pose of persons. "
    "Based on your observations, select the best option that accurately addresses "
    "the question.\n\n"
    "Question: {question}\n{options}\n\n"
    "Output your thought process within the <think> </think> tags, including "
    "analysis with either specific timestamps (xx.xx) or time ranges "
    "(xx.xx to xx.xx) in <timestep> </timestep> tags.\n\n"
    "Then, provide the letter of the best option wrapped in parentheses within "
    "the <answer> </answer> tags."
)

# Direct MCQ prompt without CoT — better for non-reasoning base models
MCQ_PROMPT_DIRECT = (
    "Carefully watch the video and pay attention to the cause and sequence of "
    "events, the detail and movement of objects and the action and pose of persons. "
    "Based on your observations, select the best option that accurately addresses "
    "the question.\n\n"
    "Question: {question}\n{options}\n\n"
    "Directly provide the letter of the best option."
)

ANSWER_PROMPT = "Best Option: ("


def build_prompt(itm, prompt_style="cot"):
    opts = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(itm["candidates"]))
    template = MCQ_PROMPT if prompt_style == "cot" else MCQ_PROMPT_DIRECT
    return template.format(question=itm["question"], options=opts)


def build_messages(itm, prompt_style="cot", fps=None):
    video = itm["video"]
    ele = {"type": "video", "video": video}
    # Use explicit fps arg, or fall back to video_fps from data (for frame dirs)
    effective_fps = fps if fps is not None else itm.get("video_fps")
    if effective_fps is not None:
        ele["fps"] = effective_fps
    user_text = build_prompt(itm, prompt_style=prompt_style)
    return [
        {"role": "system",    "content": [{"type": "text", "text": "You are a video analysis expert."}]},
        {"role": "user",      "content": [ele, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": ANSWER_PROMPT}]},
    ]


def preprocess(itm, processor, vision_process="v3", prompt_style="cot", fps=None):
    if vision_process == "origin":
        from qwen_vl_utils import process_vision_info
    else:
        from src.utils.vision_process_v3 import process_vision_info

    messages = build_messages(itm, prompt_style=prompt_style, fps=fps)
    _, video_inputs, utils = process_vision_info(messages, return_video_kwargs=True)

    text_full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    text = "<|im_end|>".join(text_full.split("<|im_end|>")[:-1])

    inputs = processor(
        text=[text],
        videos=video_inputs,
        padding=True,
        truncation=False,
        return_tensors="pt",
        do_rescale=True,
        fps=utils.get("fps"),
    )
    return inputs


# ── Answer extraction ─────────────────────────────────────────────────────────

def extract_answer(text, n_candidates):
    """Return 0-based int index of predicted option, or None."""
    # Priority 1: (A) inside <answer> tags
    answer_block = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    search_text = answer_block.group(1) if answer_block else text
    matches = re.findall(r"\(([A-Z])\)", search_text)
    if matches:
        idx = ord(matches[-1]) - ord("A")
        if 0 <= idx < n_candidates:
            return idx
    # Priority 2: standalone capital letter
    m = re.search(r"\b([A-Z])\b", search_text)
    if m:
        idx = ord(m.group(1)) - ord("A")
        if 0 <= idx < n_candidates:
            return idx
    return None


# ── Main ──────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_root", default="./dataset/mvbench")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--vision_process", default="v3", choices=["v3", "origin"])
    p.add_argument("--prompt_style", default="cot", choices=["cot", "direct"],
                   help="'cot' uses <think>/<answer> tags; 'direct' asks for letter only")
    p.add_argument("--fps", type=float, default=None,
                   help="Explicit fps to set in video element (e.g. 2.0). None uses library default.")
    p.add_argument("--curr_idx", type=int, default=0)
    p.add_argument("--total_idx", type=int, default=1)
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"results_{args.curr_idx}_{args.total_idx}.jsonl")

    # Resume
    already_done = set()
    if os.path.exists(out_file):
        with open(out_file) as f:
            for line in f:
                try:
                    already_done.add(json.loads(line)["qid"])
                except Exception:
                    pass
        print(f"Resuming: {len(already_done)} samples already done")

    samples = load_mvbench(args.data_root)
    # Shard
    shard_size = (len(samples) + args.total_idx - 1) // args.total_idx
    st = args.curr_idx * shard_size
    ed = min(len(samples), st + shard_size)
    samples = samples[st:ed]
    samples = [s for s in samples if s["qid"] not in already_done]
    print(f"Shard [{args.curr_idx}/{args.total_idx}]: {len(samples)} samples to evaluate")

    model, processor = build_model(args.model_path, args.device)

    with open(out_file, "a") as f:
        for itm in tqdm(samples, desc="MVBench"):
            try:
                inputs = preprocess(itm, processor, args.vision_process,
                                    prompt_style=args.prompt_style, fps=args.fps)
                inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                          for k, v in inputs.items()}
                out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
                generated_ids = out_ids[:, inputs["input_ids"].shape[1]:]
                output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                pred = extract_answer(output_text, len(itm["candidates"]))
                record = {
                    "qid":         itm["qid"],
                    "pred":        pred,
                    "target":      itm["answer"],
                    "task":        itm["task"],
                    "output_text": output_text,
                }
            except Exception as e:
                print(f"[ERROR] qid={itm['qid']}: {e}")
                record = {
                    "qid":         itm["qid"],
                    "pred":        None,
                    "target":      itm["answer"],
                    "task":        itm.get("task", "unknown"),
                    "output_text": f"ERROR: {e}",
                }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Done. Results saved to {out_file}")

    from sumground.evaluation.vqa.score_mvbench import score_results
    score_results(args.output_dir)


if __name__ == "__main__":
    main()
