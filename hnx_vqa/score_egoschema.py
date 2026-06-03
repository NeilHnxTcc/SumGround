"""Score EgoSchema multi-choice results."""

import argparse
import json
import os
from collections import defaultdict


def score_results(result_dir):
    records = []
    for fname in sorted(os.listdir(result_dir)):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(result_dir, fname)) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass

    if not records:
        print(f"[score] No JSONL records found in {result_dir}")
        return {}

    total_correct = sum(
        int(r.get("pred") == r.get("target"))
        for r in records if r.get("pred") is not None
    )
    total = len(records)
    acc = total_correct / total * 100 if total > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"EgoSchema Results — {result_dir}")
    print(f"{'='*50}")
    print(f"Correct : {total_correct}")
    print(f"Total   : {total}")
    print(f"Accuracy: {acc:.1f}%")
    print(f"{'='*50}\n")

    scores = {"acc": round(acc, 2), "correct": total_correct, "total": total}
    scores_path = os.path.join(result_dir, "scores.json")
    with open(scores_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Scores saved to {scores_path}")
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result_dir", required=True)
    args = p.parse_args()
    score_results(args.result_dir)


if __name__ == "__main__":
    main()
