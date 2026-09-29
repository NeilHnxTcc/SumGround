"""
VideoMME multi-choice QA evaluation (baseline inference).

2700 questions across 900 videos (3 questions per video on average).
Supports per-duration (short/medium/long) and per-domain breakdown.

Usage (from project root):
    # Single GPU
    python -m sumground.evaluation.vqa.eval_videomme \
        --model_path <ckpt_or_base_model> \
        --output_dir sumground/evaluation/vqa/results/videomme/<run_name>

    # Multi-GPU
    for i in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$i python -m sumground.evaluation.vqa.eval_videomme \
            --model_path <ckpt> --output_dir <dir> \
            --curr_idx $i --total_idx 8 &
    done && wait
"""

import argparse
import json
import os
import re
import sys

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


# ── Data loading ──────────────────────────────────────────────────────────────

def load_videomme(data_root="./dataset/videomme"):
    """Load VideoMME samples from parquet."""
    parquet_path = os.path.join(data_root, "videomme", "test-00000-of-00001.parquet")
    df = pd.read_parquet(parquet_path)
    video_dir = os.path.join(data_root, "data")

    samples = []
    for idx, row in df.iterrows():
        video_id = str(row["videoID"])
        video_path = os.path.join(video_dir, video_id + ".mp4")

        # options: array of strings like ["A. text", "B. text", ...]
        raw_opts = list(row["options"])
        candidates = []
        for opt in raw_opts:
            m = re.match(r"^[A-D]\.\s*(.*)", str(opt).strip())
            candidates.append(m.group(1).strip() if m else str(opt).strip())

        # answer: single letter "A"/"B"/"C"/"D"
        answer_letter = str(row["answer"]).strip()
        answer_idx = ord(answer_letter) - ord("A") if answer_letter in "ABCD" else 0

        samples.append({
            "video":        video_path,
            "question":     str(row["question"]),
            "candidates":   candidates,
            "answer":       answer_idx,
            "answer_letter": answer_letter,
            "video_id":     str(row["video_id"]),
            "video_idx":    video_id,
            "question_id":  str(row["question_id"]),
            "duration":     str(row["duration"]),
            "domain":       str(row["domain"]),
            "task_type":    str(row["task_type"]),
            "qid":          f"videomme|{row['question_id']}",
        })
    return samples


# ── Model loading ─────────────────────────────────────────────────────────────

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

ANSWER_PROMPT = "Best Option: ("


def build_prompt(itm):
    opts = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(itm["candidates"]))
    return MCQ_PROMPT.format(question=itm["question"], options=opts)


def build_messages(itm):
    ele = {"type": "video", "video": itm["video"]}
    return [
        {"role": "system",    "content": [{"type": "text", "text": "You are a video analysis expert."}]},
        {"role": "user",      "content": [ele, {"type": "text", "text": build_prompt(itm)}]},
        {"role": "assistant", "content": [{"type": "text", "text": ANSWER_PROMPT}]},
    ]


def preprocess(itm, processor):
    from src.utils.vision_process_v3 import process_vision_info

    messages = build_messages(itm)
    _, video_inputs, utils = process_vision_info(messages, return_video_kwargs=True)

    text_full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    text = "<|im_end|>".join(text_full.split("<|im_end|>")[:-1])

    return processor(
        text=[text],
        videos=video_inputs,
        padding=True,
        truncation=False,
        return_tensors="pt",
        do_rescale=True,
        fps=utils.get("fps"),
    )


# ── Answer extraction ─────────────────────────────────────────────────────────

def extract_answer(text, n_candidates):
    """Return 0-based int index, or None."""
    answer_block = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    search_text = answer_block.group(1) if answer_block else text
    matches = re.findall(r"\(([A-D])\)", search_text)
    if matches:
        idx = ord(matches[-1]) - ord("A")
        if 0 <= idx < n_candidates:
            return idx
    m = re.search(r"\b([A-D])\b", search_text)
    if m:
        idx = ord(m.group(1)) - ord("A")
        if 0 <= idx < n_candidates:
            return idx
    return None


# ── Main ──────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",     required=True)
    p.add_argument("--output_dir",     required=True)
    p.add_argument("--data_root",      default="./dataset/videomme")
    p.add_argument("--device",         default="cuda:0")
    p.add_argument("--max_new_tokens", type=int, default=10)
    p.add_argument("--curr_idx",       type=int, default=0)
    p.add_argument("--total_idx",      type=int, default=1)
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"results_{args.curr_idx}_{args.total_idx}.jsonl")

    already_done = set()
    if os.path.exists(out_file):
        with open(out_file) as f:
            for line in f:
                try:
                    already_done.add(json.loads(line)["qid"])
                except Exception:
                    pass
        print(f"Resuming: {len(already_done)} samples already done")

    samples = load_videomme(args.data_root)
    # Shuffle before sharding to balance video duration across GPUs
    import random
    rng = random.Random(42)
    rng.shuffle(samples)
    shard_size = (len(samples) + args.total_idx - 1) // args.total_idx
    st = args.curr_idx * shard_size
    ed = min(len(samples), st + shard_size)
    samples = samples[st:ed]
    samples = [s for s in samples if s["qid"] not in already_done]
    print(f"Shard [{args.curr_idx}/{args.total_idx}]: {len(samples)} samples to evaluate")

    model, processor = build_model(args.model_path, args.device)

    with open(out_file, "a") as f:
        for itm in tqdm(samples, desc="VideoMME"):
            try:
                inputs = preprocess(itm, processor)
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
                    "duration":    itm["duration"],
                    "domain":      itm["domain"],
                    "task_type":   itm["task_type"],
                    "output_text": output_text,
                }
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                print(f"[OOM] qid={itm['qid']}: skipped")
                record = {
                    "qid":         itm["qid"],
                    "pred":        None,
                    "target":      itm["answer"],
                    "duration":    itm.get("duration", "unknown"),
                    "domain":      itm.get("domain", "unknown"),
                    "task_type":   itm.get("task_type", "unknown"),
                    "output_text": "OOM",
                }
            except Exception as e:
                print(f"[ERROR] qid={itm['qid']}: {e}")
                record = {
                    "qid":         itm["qid"],
                    "pred":        None,
                    "target":      itm["answer"],
                    "duration":    itm.get("duration", "unknown"),
                    "domain":      itm.get("domain", "unknown"),
                    "task_type":   itm.get("task_type", "unknown"),
                    "output_text": f"ERROR: {e}",
                }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Done. Results saved to {out_file}")

    from sumground.evaluation.vqa.score_videomme import score_results
    score_results(args.output_dir)


if __name__ == "__main__":
    main()
