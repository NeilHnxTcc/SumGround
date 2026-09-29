#!/usr/bin/env python3
"""
Lightweight smoke test for MVBench / EgoSchema / VideoMME.

Runs 3 samples per benchmark on a single GPU to verify:
  - Data loading (video paths exist, fields correct)
  - Model inference (no crash, output decoded)
  - Answer extraction (returns int or None)

Usage (from project root):
    python -m sumground.evaluation.vqa.smoke_test --model_path <base_model_or_ckpt> [--device cuda:0]
"""

import argparse
import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_benchmark(name, samples, model, processor, total_pixels, extract_fn, n=3):
    print(f"\n{'='*60}")
    print(f"  {name}  ({len(samples)} total samples, testing first {n})")
    print(f"{'='*60}")

    from src.utils.vision_process_v3 import process_vision_info

    passed = 0
    for i, itm in enumerate(samples[:n]):
        print(f"\n  [{i+1}/{n}] qid={itm['qid']}")
        print(f"  video : {itm['video']}")
        print(f"  exists: {os.path.exists(itm['video'])}")

        try:
            # Build messages
            opts = "\n".join(f"{chr(ord('A')+j)}. {c}" for j, c in enumerate(itm["candidates"]))
            prompt = (
                "Carefully watch the video and pay attention to the cause and sequence of "
                "events, the detail and movement of objects and the action and pose of persons. "
                "Based on your observations, select the best option that accurately addresses "
                f"the question.\n\nQuestion: {itm['question']}\n{opts}\n\n"
                "Output your thought process within the <think> </think> tags, including "
                "analysis with either specific timestamps (xx.xx) or time ranges "
                "(xx.xx to xx.xx) in <timestep> </timestep> tags.\n\n"
                "Then, provide the letter of the best option wrapped in parentheses within "
                "the <answer> </answer> tags."
            )
            messages = [
                {"role": "system",    "content": [{"type": "text", "text": "You are a video analysis expert."}]},
                {"role": "user",      "content": [
                    {"type": "video", "video": itm["video"], "total_pixels": total_pixels},
                    {"type": "text",  "text": prompt},
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "Best Option: ("}]},
            ]

            _, video_inputs, utils = process_vision_info(messages, return_video_kwargs=True)
            text_full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            text = "<|im_end|>".join(text_full.split("<|im_end|>")[:-1])

            inputs = processor(
                text=[text], videos=video_inputs,
                padding=True, truncation=False,
                return_tensors="pt", do_rescale=True,
                fps=utils.get("fps"),
            )
            inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=64)
            generated_ids = out_ids[:, inputs["input_ids"].shape[1]:]
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            pred = extract_fn(output_text, len(itm["candidates"]))
            target = itm["answer"]

            print(f"  output: {repr(output_text[:80])}")
            print(f"  pred={pred}  target={target}  correct={pred==target}")
            passed += 1

        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()

    print(f"\n  Result: {passed}/{n} samples passed without error")
    return passed == n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n", type=int, default=3, help="Samples per benchmark")
    p.add_argument("--total_pixels", type=int, default=3584 * 28 * 28)
    p.add_argument("--benchmarks", nargs="*",
                   default=["mvbench", "egoschema", "videomme"],
                   choices=["mvbench", "egoschema", "videomme"])
    args = p.parse_args()

    print(f"Loading model from: {args.model_path}")
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(args.model_path, use_fast=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype="auto", device_map=args.device,
        attn_implementation="flash_attention_2",
    )
    model.eval()
    print("Model loaded.\n")

    import re
    def extract(text, n_cands):
        ab = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        st = ab.group(1) if ab else text
        ms = re.findall(r"\(([A-E])\)", st)
        if ms:
            idx = ord(ms[-1]) - ord("A")
            if 0 <= idx < n_cands: return idx
        m = re.search(r"\b([A-E])\b", st)
        if m:
            idx = ord(m.group(1)) - ord("A")
            if 0 <= idx < n_cands: return idx
        return None

    results = {}

    if "mvbench" in args.benchmarks:
        from sumground.evaluation.vqa.eval_mvbench import load_mvbench
        samples = load_mvbench("./dataset/mvbench")
        results["mvbench"] = test_benchmark("MVBench", samples, model, processor,
                                            args.total_pixels, extract, args.n)

    if "egoschema" in args.benchmarks:
        from sumground.evaluation.vqa.eval_egoschema import load_egoschema
        samples = load_egoschema("./dataset/egoschema", "subset")
        results["egoschema"] = test_benchmark("EgoSchema", samples, model, processor,
                                              args.total_pixels, extract, args.n)

    if "videomme" in args.benchmarks:
        from sumground.evaluation.vqa.eval_videomme import load_videomme
        samples = load_videomme("./dataset/videomme")
        results["videomme"] = test_benchmark("VideoMME", samples, model, processor,
                                             args.total_pixels, extract, args.n)

    print(f"\n{'='*60}")
    print("  Smoke Test Summary")
    print(f"{'='*60}")
    all_pass = True
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {name:<15} {status}")
        if not ok:
            all_pass = False
    print(f"{'='*60}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
