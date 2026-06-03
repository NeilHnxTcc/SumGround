"""
Evaluation script for 5 temporal grounding benchmarks:
  - activitynet_captions
  - charades_sta
  - ego4d_nlq
  - tacos
  - qvhighlights

Usage:
    cd src/vllm_inference
    python eval_benchmarks.py --dataset activitynet_captions charades_sta ego4d_nlq tacos qvhighlights \
        --split test --model_name <model_name>
"""

import argparse
import json
import os
import random

import numpy as np
from data.data_loader import (
    load_activitynet_captions,
    load_charades_sta,
    load_ego4d_nlq,
    load_tacos,
    load_qvhighlights,
    load_long_video_subset,
)

random.seed(42)

SUPPORTED_DATASETS = [
    "activitynet_captions",
    "charades_sta",
    "ego4d_nlq",
    "tacos",
    "qvhighlights",
    "long_video_subset",
]

LOAD_FUNC_MAP = {
    "activitynet_captions": load_activitynet_captions,
    "charades_sta": load_charades_sta,
    "ego4d_nlq": load_ego4d_nlq,
    "tacos": load_tacos,
    "qvhighlights": load_qvhighlights,
    "long_video_subset": load_long_video_subset,
}


def get_args():
    parser = argparse.ArgumentParser(
        description="Evaluation for temporal grounding benchmarks"
    )
    parser.add_argument(
        "--dataset",
        default=SUPPORTED_DATASETS,
        help="Specify the dataset(s) to evaluate.",
        choices=SUPPORTED_DATASETS,
        nargs="+",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split (test/val/train)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="kl_cot_gaussian_03_iouv2_2500",
        help="Model name (used to locate result directory)",
    )
    return parser.parse_args()


def find_dataset_results(dataset_name, split, model_name):
    """
    Find result directories under logs/eval/{model_name}/{dataset_name}/{split}
    """
    data_dirs = []
    eval_root = f"./logs/eval/{model_name}"
    if not os.path.exists(eval_root):
        return data_dirs
    for data_dir in os.listdir(eval_root):
        if dataset_name in data_dir:
            data_dir_full = os.path.join(eval_root, data_dir)
            if os.path.isdir(data_dir_full):
                for split_dir in os.listdir(data_dir_full):
                    if split in split_dir:
                        data_dirs.append(os.path.join(data_dir_full, split_dir))
    return sorted(data_dirs)


def merge_intervals(intervals):
    """Merge overlapping intervals into non-overlapping intervals.

    Args:
        intervals: list of [start, end] pairs.

    Returns:
        List of merged [start, end] pairs, sorted by start time.
    """
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def compute_IoU(pred, gt):
    """Compute the IoU given predicted and ground truth windows.

    For multi-window GT (e.g., qvhighlights), we compute:
        IoU_sample = IoU(P, g_1 ∪ g_2 ∪ … ∪ g_n)
    i.e., we first merge all GT windows into a union set, then compute
    the intersection and union between pred and the merged GT set.
    """
    assert isinstance(pred, list) and isinstance(gt, list)
    pred_is_list = isinstance(pred[0], list)
    gt_is_list = isinstance(gt[0], list)
    if not pred_is_list:
        pred = [pred]
    if not gt_is_list:
        gt = [gt]

    # Merge GT windows into non-overlapping union intervals
    gt_merged = merge_intervals([list(g) for g in gt])

    # Merge pred windows into non-overlapping union intervals
    pred_merged = merge_intervals([list(p) for p in pred])

    # Compute intersection between pred_merged and gt_merged
    # Using a two-pointer sweep over sorted intervals
    intersection = 0.0
    i, j = 0, 0
    while i < len(pred_merged) and j < len(gt_merged):
        inter_left = max(pred_merged[i][0], gt_merged[j][0])
        inter_right = min(pred_merged[i][1], gt_merged[j][1])
        if inter_left < inter_right:
            intersection += inter_right - inter_left
        # Advance the pointer with the smaller endpoint
        if pred_merged[i][1] < gt_merged[j][1]:
            i += 1
        else:
            j += 1

    # Compute total length of pred_merged and gt_merged
    pred_total = sum(p[1] - p[0] for p in pred_merged)
    gt_total = sum(g[1] - g[0] for g in gt_merged)
    union = pred_total + gt_total - intersection

    if union <= 0:
        overlap = 0.0
    else:
        overlap = intersection / union

    return overlap


def load_scored_data(data_dir, datasetname):
    """
    Load inference results from JSONL files and compute IoU scores.
    All 5 benchmarks are temporal grounding tasks using IoU.
    """
    data = {}
    cnt = 0
    skipped = 0
    for file in os.listdir(data_dir):
        if "jsonl" not in file:
            continue
        # Skip error/skipped sample files that lack "pred" key
        if file.startswith("skipped_samples"):
            continue
        file_path = os.path.join(data_dir, file)
        for line in open(file_path):
            tmp = json.loads(line)
            cnt += 1
            # Gracefully handle entries missing "pred" (e.g. failed samples)
            if "pred" not in tmp:
                skipped += 1
                continue
            score = 0.0
            if None not in tmp["pred"]:
                target = tmp["target"]
                pred = tmp["pred"]
                # compute_IoU handles both single and multi-window GT
                # For multi-window GT: IoU(P, g_1 ∪ g_2 ∪ … ∪ g_n)
                score = compute_IoU(pred, target)
            data[tmp["qid"]] = score
    if skipped > 0:
        print(f"[load_scored_data] Skipped {skipped} entries without 'pred' key.")
    return data


def calc_score(difficulty_data_dict, datasetname):
    """
    Calculate temporal grounding metrics: mIoU, R1@0.3, R1@0.5, R1@0.7.
    """
    data = list(difficulty_data_dict.values())
    scores = {}
    scores["mIoU"] = np.mean([itm for itm in data]) * 100
    for threshold in [0.3, 0.5, 0.7]:
        cnt = len([itm for itm in data if itm > threshold])
        score = cnt / len(difficulty_data_dict) * 100.0
        scores[threshold] = score
    scores["avg"] = sum(scores.values()) / len(scores)
    return scores


def main(args):
    for dataset in args.dataset:
        if dataset not in LOAD_FUNC_MAP:
            print(f"[WARNING] Unknown dataset: {dataset}, skipping.")
            continue

        load_func = LOAD_FUNC_MAP[dataset]
        print(f"\n{'='*15} {dataset} {'='*15}")

        result_dirs = find_dataset_results(dataset, args.split, args.model_name)
        if not result_dirs:
            print(f"  No result directories found for {dataset} (split={args.split}, model={args.model_name})")
            print(f"  Expected path pattern: ./logs/eval/{args.model_name}/*{dataset}*/*{args.split}*/")
            continue

        for data_dir in result_dirs:
            print(f"  data_dir: {data_dir}")

            difficulty_data_dict = load_scored_data(data_dir, dataset)
            if len(difficulty_data_dict) == 0:
                print(f"  No scored data found in {data_dir}")
                continue

            print(f"  Evaluated samples: {len(difficulty_data_dict)}")
            scores = calc_score(difficulty_data_dict, dataset)
            for k, v in scores.items():
                print(f"  R1@{k}: {v:.2f}")

            scores_path = os.path.join(data_dir, "scores.json")
            with open(scores_path, "w") as f:
                json.dump(scores, f, indent=4)
            print(f"  Scores saved to {scores_path}")


if __name__ == "__main__":
    args = get_args()
    main(args)
