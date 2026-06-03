"""Score VideoMME multi-choice results with duration/domain/task_type breakdown."""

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

    def _acc(recs):
        if not recs:
            return 0.0, 0, 0
        valid = [r for r in recs if r.get("pred") is not None]
        if not valid:
            return 0.0, 0, len(recs)
        correct = sum(int(r["pred"] == r["target"]) for r in valid)
        # 分母用全部记录数（含 ERROR），如此 OOM 会拉低准确率，反映真实情况
        # 若只想统计有效预测，改为 len(valid)
        total_recs = len(recs)
        return correct / total_recs * 100, correct, total_recs

    total_acc, total_correct, total = _acc(records)

    # Per-duration breakdown
    by_duration = defaultdict(list)
    by_domain = defaultdict(list)
    by_task = defaultdict(list)
    for r in records:
        by_duration[r.get("duration", "unknown")].append(r)
        by_domain[r.get("domain", "unknown")].append(r)
        by_task[r.get("task_type", "unknown")].append(r)

    print(f"\n{'='*65}")
    print(f"VideoMME Results — {result_dir}")
    print(f"{'='*65}")

    print(f"\n--- By Duration ---")
    print(f"{'Duration':<15} {'Correct':>8} {'Total':>8} {'Acc':>8}")
    print(f"{'-'*42}")
    dur_scores = {}
    for dur in ["short", "medium", "long"]:
        if dur in by_duration:
            acc, cor, tot = _acc(by_duration[dur])
            dur_scores[dur] = round(acc, 2)
            print(f"{dur:<15} {cor:>8} {tot:>8} {acc:>7.1f}%")

    print(f"\n--- By Domain ---")
    print(f"{'Domain':<30} {'Correct':>8} {'Total':>8} {'Acc':>8}")
    print(f"{'-'*57}")
    dom_scores = {}
    for dom in sorted(by_domain.keys()):
        acc, cor, tot = _acc(by_domain[dom])
        dom_scores[dom] = round(acc, 2)
        print(f"{dom:<30} {cor:>8} {tot:>8} {acc:>7.1f}%")

    print(f"\n--- By Task Type ---")
    print(f"{'Task Type':<30} {'Correct':>8} {'Total':>8} {'Acc':>8}")
    print(f"{'-'*57}")
    task_scores = {}
    for task in sorted(by_task.keys()):
        acc, cor, tot = _acc(by_task[task])
        task_scores[task] = round(acc, 2)
        print(f"{task:<30} {cor:>8} {tot:>8} {acc:>7.1f}%")

    print(f"\n{'='*65}")
    print(f"{'Overall':<30} {total_correct:>8} {total:>8} {total_acc:>7.1f}%")
    print(f"{'='*65}\n")

    scores = {
        "overall": round(total_acc, 2),
        "total": total,
        "by_duration": dur_scores,
        "by_domain": dom_scores,
        "by_task_type": task_scores,
    }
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
