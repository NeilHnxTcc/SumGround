"""
Qwen2.5-VL multi-benchmark VQA evaluation.

Uses Qwen2_5_VLForConditionalGeneration with the project's vision_process_v3
processor. Supports full model checkpoints and LoRA adapters.

Supports 4 benchmarks: tempcompass / mvbench / egoschema / videomme

Usage (from project root):
    # Single GPU
    python -m sumground.evaluation.vqa.eval_qwen25vl_allbench \\
        --benchmark mvbench \\
        --model_path /path/to/ckpt \\
        --output_dir sumground/evaluation/vqa/results/mvbench/my_run

    # Multi-GPU
    for i in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$i python -m sumground.evaluation.vqa.eval_qwen25vl_allbench \\
            --benchmark videomme \\
            --model_path /path/to/ckpt \\
            --output_dir sumground/evaluation/vqa/results/videomme/my_run \\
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


# ── Prompt ────────────────────────────────────────────────────────────────────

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


# ── Model loading ─────────────────────────────────────────────────────────────

def _is_lora(path):
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def build_model(model_path, device="cuda:0"):
    """Load Qwen2.5-VL, optionally with a LoRA adapter."""
    if _is_lora(model_path):
        assert PEFT_AVAILABLE, "peft not installed; cannot load LoRA checkpoint"
        base_path = json.load(
            open(os.path.join(model_path, "adapter_config.json"))
        )["base_model_name_or_path"]
        processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        processor.tokenizer.padding_side = "left"
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_path,
            torch_dtype="auto",
            device_map=device,
            attn_implementation="flash_attention_2",
        )
        model = PeftModel.from_pretrained(base, model_path)
        model.eval()
        return model, processor

    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map=device,
        attn_implementation="flash_attention_2",
    )
    model.eval()
    return model, processor


# ── Preprocessing ─────────────────────────────────────────────────────────────

def build_messages(itm, fps):
    opts = "\n".join(
        f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(itm["candidates"])
    )
    user_text = MCQ_PROMPT.format(question=itm["question"], options=opts)
    ele = {"type": "video", "video": itm["video"], "fps": fps}
    return [
        {"role": "system",    "content": [{"type": "text", "text": "You are a video analysis expert."}]},
        {"role": "user",      "content": [ele, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": ANSWER_PROMPT}]},
    ]


def preprocess(itm, processor, fps):
    from src.utils.vision_process_v3 import process_vision_info

    messages = build_messages(itm, fps)
    _, video_inputs, utils = process_vision_info(messages, return_video_kwargs=True)

    text_full = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    # Drop the trailing <|im_end|> to keep the assistant prefix open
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
    matches = re.findall(r"\(([A-Z])\)", search_text)
    if matches:
        idx = ord(matches[-1]) - ord("A")
        if 0 <= idx < n_candidates:
            return idx
    m = re.search(r"\b([A-Z])\b", search_text)
    if m:
        idx = ord(m.group(1)) - ord("A")
        if 0 <= idx < n_candidates:
            return idx
    return None


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(benchmark, data_root):
    """Load samples for the given benchmark; unify option field to 'candidates'."""
    hnx_dir = os.path.dirname(__file__)
    sys.path.insert(0, hnx_dir)

    if benchmark == "tempcompass":
        from eval_tempcompass import load_tempcompass_multichoice
        samples = load_tempcompass_multichoice(data_root or "./dataset/tempcompass")
        for s in samples:
            if "candidates" not in s and "options" in s:
                s["candidates"] = s["options"]
        return samples

    elif benchmark == "mvbench":
        from eval_mvbench import load_mvbench
        return load_mvbench(data_root or "./dataset/mvbench")

    elif benchmark == "egoschema":
        from eval_egoschema import load_egoschema
        return load_egoschema(data_root or "./dataset/egoschema", split="subset")

    elif benchmark == "videomme":
        from eval_videomme import load_videomme
        return load_videomme(data_root or "./dataset/videomme")

    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def get_qid(itm):
    return itm.get("qid", str(id(itm)))


def get_extra_fields(itm, benchmark):
    extras = {}
    if benchmark == "tempcompass":
        extras["dimension"] = itm.get("dimension", "unknown")
    elif benchmark == "mvbench":
        extras["task"] = itm.get("task", "unknown")
    elif benchmark == "videomme":
        for k in ("duration", "domain", "task_type"):
            if k in itm:
                extras[k] = itm[k]
    return extras


# ── Scoring ───────────────────────────────────────────────────────────────────

def run_score(benchmark, output_dir):
    hnx_dir = os.path.dirname(__file__)
    sys.path.insert(0, hnx_dir)
    if benchmark == "tempcompass":
        from score_tempcompass import score_results
    elif benchmark == "mvbench":
        from score_mvbench import score_results
    elif benchmark == "egoschema":
        from score_egoschema import score_results
    elif benchmark == "videomme":
        from score_videomme import score_results
    else:
        return
    score_results(output_dir)


# ── Main ──────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser(
        description="Qwen2.5-VL — multi-benchmark VQA evaluation"
    )
    p.add_argument("--benchmark", required=True,
                   choices=["tempcompass", "mvbench", "egoschema", "videomme"])
    p.add_argument("--model_path",
                   default=os.environ.get("MODEL_PATH", "Qwen/Qwen2.5-VL-7B-Instruct"),
                   help="Full model checkpoint dir or LoRA adapter dir")
    p.add_argument("--output_dir",  required=True)
    p.add_argument("--data_root",   default=None)
    p.add_argument("--device",      default="cuda:0")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--fps",         type=int, default=2)
    p.add_argument("--curr_idx",    type=int, default=0)
    p.add_argument("--total_idx",   type=int, default=1)
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(
        args.output_dir, f"results_{args.curr_idx}_{args.total_idx}.jsonl"
    )

    # Resume from existing results
    already_done = set()
    if os.path.exists(out_file):
        with open(out_file) as f:
            for line in f:
                try:
                    already_done.add(json.loads(line)["qid"])
                except Exception:
                    pass
        print(f"Resuming: {len(already_done)} samples already done")

    samples = load_data(args.benchmark, args.data_root)

    shard_size = (len(samples) + args.total_idx - 1) // args.total_idx
    st = args.curr_idx * shard_size
    ed = min(len(samples), st + shard_size)
    samples = samples[st:ed]
    samples = [s for s in samples if get_qid(s) not in already_done]
    print(f"Shard [{args.curr_idx}/{args.total_idx}]: {len(samples)} samples to evaluate")

    model, processor = build_model(args.model_path, args.device)

    with open(out_file, "a") as f:
        for itm in tqdm(samples, desc=f"Qwen2.5VL/{args.benchmark}"):
            qid = get_qid(itm)
            try:
                inputs = preprocess(itm, processor, args.fps)
                inputs = {
                    k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                    for k, v in inputs.items()
                }
                out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
                generated_ids = out_ids[:, inputs["input_ids"].shape[1]:]
                output_text = processor.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0]
                pred = extract_answer(output_text, len(itm["candidates"]))
                record = {
                    "qid":         qid,
                    "pred":        pred,
                    "target":      itm["answer"],
                    "output_text": output_text,
                    **get_extra_fields(itm, args.benchmark),
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[OOM] qid={qid}: skipped")
                record = {
                    "qid":         qid,
                    "pred":        None,
                    "target":      itm.get("answer"),
                    "output_text": "OOM",
                    **get_extra_fields(itm, args.benchmark),
                }
            except Exception as e:
                import traceback
                print(f"[ERROR] qid={qid}: {e}")
                traceback.print_exc()
                record = {
                    "qid":         qid,
                    "pred":        None,
                    "target":      itm.get("answer"),
                    "output_text": f"ERROR: {e}",
                    **get_extra_fields(itm, args.benchmark),
                }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Done. Results saved to {out_file}")

    if args.curr_idx == 0 and args.total_idx == 1:
        run_score(args.benchmark, args.output_dir)


if __name__ == "__main__":
    main()
