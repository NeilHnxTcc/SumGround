"""
TempCompass multi-choice QA evaluation.

Usage (from project root):
    python -m sumground.evaluation.vqa.eval_tempcompass \
        --model_path <ckpt_or_base_model> \
        --output_dir sumground/evaluation/vqa/results/tempcompass/<run_name> \
        [--device cuda:0] [--batch_size 1] [--max_new_tokens 256]

Results are saved as JSONL files per GPU shard, then scored automatically.
"""

import argparse
import json
import os
import re
import sys

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_tempcompass_multichoice(data_root="./dataset/tempcompass"):
    """Load TempCompass multi-choice split.  Returns list of dicts."""
    import datasets as hf_datasets
    data_path = os.path.join(data_root, "multi-choice")
    data = hf_datasets.load_dataset("parquet", split="test", data_dir=data_path, streaming=True)

    samples = []
    for itm in data:
        video_path = os.path.join(data_root, "videos", itm["video_id"] + ".mp4")
        question_raw = itm["question"]
        answer_raw = itm["answer"]          # e.g. "A" or "(A)"
        dimension = itm.get("dim", "unknown")

        # Parse question + options from the raw text
        # Format: "question text\nA. opt1\nB. opt2\nC. opt3\n..."
        lines = question_raw.strip().split("\n")
        question_text = lines[0].strip()
        options = []
        for line in lines[1:]:
            line = line.strip()
            m_opt = re.match(r"^([A-Z])\.\s*(.*)", line)
            if m_opt:
                options.append(m_opt.group(2).strip())

        # Parse answer: format is "A. option text" — extract leading letter
        m = re.match(r"^([A-Z])\.", answer_raw.strip())
        answer_idx = ord(m.group(1)) - ord("A") if m else 0

        samples.append({
            "video": video_path,
            "question": question_text,
            "options": options,
            "answer": answer_idx,
            "dimension": dimension,
            "qid": f"tempcompass|multi-choice|{itm['video_id']}|{dimension}",
        })
    return samples


# ──────────────────────────────────────────────────────────────────────────────
# Model helpers
# ──────────────────────────────────────────────────────────────────────────────

def _is_lora(path):
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def build_model(model_path, device):
    if _is_lora(model_path):
        assert PEFT_AVAILABLE, "peft not installed; needed for LoRA checkpoints"
        with open(os.path.join(model_path, "adapter_config.json")) as f:
            cfg = json.load(f)
        base_path = cfg["base_model_name_or_path"]
        print(f"[LoRA] base={base_path}  adapter={model_path}")
        processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        processor.tokenizer.padding_side = "left"
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_path, torch_dtype="auto", device_map=device,
            attn_implementation="flash_attention_2",
        )
        model = PeftModel.from_pretrained(base, model_path)
    else:
        print(f"[Full model] {model_path}")
        processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        processor.tokenizer.padding_side = "left"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype="auto", device_map=device,
            attn_implementation="flash_attention_2",
        )
    model.eval()
    return model, processor


# ──────────────────────────────────────────────────────────────────────────────
# Prompt / preprocessing
# ──────────────────────────────────────────────────────────────────────────────

MCQ_PROMPT = (
    "Carefully watch the video and pay attention to the cause and sequence of "
    "events, the detail and movement of objects and the action and pose of persons. "
    "Based on your observations, select the best option that accurately addresses "
    "the question.\n\n"
    "Output your thought process within the <think> </think> tags, including "
    "analysis with either specific timestamps (xx.xx) or time ranges "
    "(xx.xx to xx.xx) in <timestep> </timestep> tags.\n\n"
    "Then, provide the letter of the best option wrapped in parentheses within "
    "the <answer> </answer> tags.\n\n"
    "Question: {question}\n{options}"
)

ANSWER_PROMPT = "Best Option: ("


def build_prompt(itm):
    opts = "\n".join(f"{chr(ord('A')+i)}. {o}" for i, o in enumerate(itm["options"]))
    return MCQ_PROMPT.format(question=itm["question"], options=opts)


def build_messages(itm):
    ele = {"type": "video", "video": itm["video"]}
    user_text = build_prompt(itm)
    return [
        {"role": "system",    "content": [{"type": "text", "text": "You are a video analysis expert."}]},
        {"role": "user",      "content": [ele, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": ANSWER_PROMPT}]},
    ]


def preprocess(itm, processor, vision_process="v3"):
    if vision_process == "origin":
        from qwen_vl_utils import process_vision_info
    else:
        from src.utils.vision_process_v3 import process_vision_info

    messages = build_messages(itm)
    _, video_inputs, utils = process_vision_info(messages, return_video_kwargs=True)

    # Build text with pre-filled assistant turn (no trailing <|im_end|>)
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


# ──────────────────────────────────────────────────────────────────────────────
# Answer extraction
# ──────────────────────────────────────────────────────────────────────────────

def extract_answer(text):
    """Return int index (0-based) of the predicted option, or None."""
    # Priority 1: (A) style inside <answer> tags
    answer_block = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    search_text = answer_block.group(1) if answer_block else text
    matches = re.findall(r"\(([A-Z])\)", search_text)
    if matches:
        return ord(matches[-1]) - ord("A")
    # Priority 2: standalone capital letter
    m = re.search(r"\b([A-Z])\b", search_text)
    if m:
        return ord(m.group(1)) - ord("A")
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_root", default="./dataset/tempcompass")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Only batch_size=1 is supported (sequential inference)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--vision_process", default="v3", choices=["v3", "origin"])
    p.add_argument("--curr_idx", type=int, default=0, help="Shard index")
    p.add_argument("--total_idx", type=int, default=1, help="Total shards")
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"results_{args.curr_idx}_{args.total_idx}.jsonl")

    # Resume: load already finished qids
    already_done = set()
    if os.path.exists(out_file):
        with open(out_file) as f:
            for line in f:
                try:
                    already_done.add(json.loads(line)["qid"])
                except Exception:
                    pass
        print(f"Resuming: {len(already_done)} samples already done")

    # Load data
    samples = load_tempcompass_multichoice(args.data_root)
    # Shard
    shard_size = (len(samples) + args.total_idx - 1) // args.total_idx
    st = args.curr_idx * shard_size
    ed = min(len(samples), st + shard_size)
    samples = samples[st:ed]
    samples = [s for s in samples if s["qid"] not in already_done]
    print(f"Shard [{args.curr_idx}/{args.total_idx}]: {len(samples)} samples to evaluate")

    model, processor = build_model(args.model_path, args.device)

    with open(out_file, "a") as f:
        for itm in tqdm(samples, desc="Evaluating"):
            try:
                inputs = preprocess(itm, processor, args.vision_process)
                inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                          for k, v in inputs.items()}

                out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
                # Only decode newly generated tokens (skip input prompt)
                generated_ids = out_ids[:, inputs["input_ids"].shape[1]:]
                output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

                pred = extract_answer(output_text)
                record = {
                    "qid": itm["qid"],
                    "pred": pred,
                    "target": itm["answer"],
                    "dimension": itm["dimension"],
                    "output_text": output_text,
                }
            except Exception as e:
                print(f"[ERROR] qid={itm['qid']}: {e}")
                record = {
                    "qid": itm["qid"],
                    "pred": None,
                    "target": itm["answer"],
                    "dimension": itm.get("dimension", "unknown"),
                    "output_text": f"ERROR: {e}",
                }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Done. Results saved to {out_file}")

    # Auto score
    from score_tempcompass import score_results
    score_results(args.output_dir)


if __name__ == "__main__":
    main()
