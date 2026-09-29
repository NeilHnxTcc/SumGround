"""
Summarize all benchmark evaluation results.

Usage:
    python -m sumground.evaluation.vqa.summarize_results
    python -m sumground.evaluation.vqa.summarize_results --results_dir sumground/evaluation/vqa/results
"""

import argparse
import json
import os


BENCHMARKS = ["tempcompass", "mvbench", "egoschema", "videomme"]
MODELS = ["qwen25vl_7b_base", "time_r1_ckpt3500", "unitime"]
MODEL_LABELS = {
    "qwen25vl_7b_base": "Qwen2.5-VL-7B (base)",
    "time_r1_ckpt3500": "Time-R1 ckpt-3500",
    "unitime":          "UniTime (Qwen2-VL+LoRA)",
}


def load_score(results_dir, benchmark, model):
    path = os.path.join(results_dir, benchmark, model, "scores.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def get_main_score(benchmark, scores):
    """Return the single headline accuracy number for each benchmark."""
    if scores is None:
        return None
    if benchmark == "tempcompass":
        return scores.get("avg")
    elif benchmark == "mvbench":
        return scores.get("avg")
    elif benchmark == "egoschema":
        return scores.get("acc")
    elif benchmark == "videomme":
        return scores.get("overall")
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="sumground/evaluation/vqa/results")
    args = p.parse_args()

    print(f"\n{'='*70}")
    print(f"  Benchmark Evaluation Summary")
    print(f"  Results dir: {args.results_dir}")
    print(f"{'='*70}")

    # Header
    col_w = 22
    print(f"\n{'Benchmark':<20}", end="")
    for model in MODELS:
        print(f"  {MODEL_LABELS[model]:<{col_w}}", end="")
    print()
    print("-" * (20 + (col_w + 2) * len(MODELS)))

    for benchmark in BENCHMARKS:
        print(f"{benchmark:<20}", end="")
        for model in MODELS:
            scores = load_score(args.results_dir, benchmark, model)
            val = get_main_score(benchmark, scores)
            if val is None:
                print(f"  {'—':<{col_w}}", end="")
            else:
                print(f"  {val:.1f}%{'':<{col_w - 6}}", end="")
        print()

    print("-" * (20 + (col_w + 2) * len(MODELS)))
    print()

    # Detailed breakdown per benchmark
    for benchmark in BENCHMARKS:
        any_result = False
        for model in MODELS:
            scores = load_score(args.results_dir, benchmark, model)
            if scores:
                any_result = True
                break
        if not any_result:
            continue

        print(f"\n--- {benchmark.upper()} ---")

        if benchmark == "tempcompass":
            dims = ["action", "attribute_change", "direction", "order", "speed", "avg"]
            print(f"  {'Dimension':<20}", end="")
            for m in MODELS:
                print(f"  {MODEL_LABELS[m]:<{col_w}}", end="")
            print()
            for dim in dims:
                print(f"  {dim:<20}", end="")
                for m in MODELS:
                    s = load_score(args.results_dir, benchmark, m)
                    v = s.get(dim) if s else None
                    print(f"  {f'{v:.1f}%' if v is not None else '—':<{col_w}}", end="")
                print()

        elif benchmark == "mvbench":
            # collect all tasks
            tasks = set()
            for m in MODELS:
                s = load_score(args.results_dir, benchmark, m)
                if s:
                    tasks.update(k for k in s if k not in ("avg", "total"))
            print(f"  {'Task':<35}", end="")
            for m in MODELS:
                print(f"  {MODEL_LABELS[m]:<{col_w}}", end="")
            print()
            for task in sorted(tasks) + ["avg"]:
                print(f"  {task:<35}", end="")
                for m in MODELS:
                    s = load_score(args.results_dir, benchmark, m)
                    v = s.get(task) if s else None
                    print(f"  {f'{v:.1f}%' if v is not None else '—':<{col_w}}", end="")
                print()

        elif benchmark == "egoschema":
            print(f"  {'Metric':<20}", end="")
            for m in MODELS:
                print(f"  {MODEL_LABELS[m]:<{col_w}}", end="")
            print()
            for key in ["acc", "correct", "total"]:
                print(f"  {key:<20}", end="")
                for m in MODELS:
                    s = load_score(args.results_dir, benchmark, m)
                    v = s.get(key) if s else None
                    suffix = "%" if key == "acc" else ""
                    print(f"  {f'{v}{suffix}' if v is not None else '—':<{col_w}}", end="")
                print()

        elif benchmark == "videomme":
            print(f"  {'Metric':<25}", end="")
            for m in MODELS:
                print(f"  {MODEL_LABELS[m]:<{col_w}}", end="")
            print()
            # Duration
            for dur in ["short", "medium", "long", "overall"]:
                if dur == "overall":
                    print(f"  {'overall':<25}", end="")
                    for m in MODELS:
                        s = load_score(args.results_dir, benchmark, m)
                        v = s.get("overall") if s else None
                        print(f"  {f'{v:.1f}%' if v is not None else '—':<{col_w}}", end="")
                else:
                    print(f"  {f'duration:{dur}':<25}", end="")
                    for m in MODELS:
                        s = load_score(args.results_dir, benchmark, m)
                        v = s.get("by_duration", {}).get(dur) if s else None
                        print(f"  {f'{v:.1f}%' if v is not None else '—':<{col_w}}", end="")
                print()

    print()


if __name__ == "__main__":
    main()
