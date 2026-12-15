"""Summarize a baseline run folder: usage, finish reasons and extraction failures.

Usage: python3 runs/coding-baseline/inspect_run.py runs/coding-baseline/<stamp>
"""
import collections
import json
import sys
from pathlib import Path


def main(folder):
    folder = Path(folder)
    samples = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines() if line]
    empty = [s for s in samples if not s["solution"]]
    print(f"samples: {len(samples)}  empty solution: {len(empty)}")
    print("  finish reasons, all:  ", dict(collections.Counter(s["finish_reason"] for s in samples)))
    print("  finish reasons, empty:", dict(collections.Counter(s["finish_reason"] for s in empty)))
    print("  empty by dataset:     ", dict(collections.Counter(s["dataset"] for s in empty)))
    tokens = [s["output_tokens"] for s in empty]
    if tokens:
        print(f"  empty output tokens: min {min(tokens)} mean {sum(tokens) / len(tokens):.0f} max {max(tokens)}")
    scores_path = folder / "scores.jsonl"
    if scores_path.exists():
        scores = [json.loads(line) for line in scores_path.read_text().splitlines() if line]
        print(f"scores: {len(scores)}")
        for dataset in sorted({s["dataset"] for s in scores}):
            for seed in sorted({s["seed"] for s in scores}):
                group = [s for s in scores if s["dataset"] == dataset and s["seed"] == seed]
                passed = sum(s["passed"] for s in group)
                print(f"  {dataset} seed {seed}: {passed}/{len(group)} = {passed / len(group):.3f}")
    print("sample keys:", sorted(samples[0]))


if __name__ == "__main__":
    main(sys.argv[1])
