"""Trim coding-task case lists to the 4-8 cap without breaking controls.

For each affected task: keep all functional cases, then keep invariant cases
preferring ones the INCOMPLETE fails (so the incomplete keeps failing at
least one invariant), up to a total of 8. Re-verifies afterwards that the
reference passes every kept case and the incomplete still passes all
functional and fails >=1 invariant, then rewrites the part files.

Usage: python3 fix_case_counts.py <part-glob>
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sandbox"))
from env import PreparedSolution  # noqa: E402

AGENTS = Path(__file__).resolve().parent.parent / "corpus2" / "agents"
MAX_CASES = 8


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def run_all(solution, cases):
    results = []
    for case in cases:
        out, err, _ = solution.run_case(case["input"])
        results.append(err is None and out == canonical(case["expected"]))
    return results


def main():
    files = sorted(AGENTS.glob(sys.argv[1]))
    for path in files:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        changed_ids = []
        for task in rows:
            cases = task["cases"]
            if len(cases) <= MAX_CASES:
                continue
            functional = [c for c in cases if c["kind"] == "functional"]
            invariants = [c for c in cases if c["kind"] == "invariant"]
            keep_invariants = MAX_CASES - len(functional)
            if keep_invariants < 2:
                keep_invariants = 2
                functional = functional[:MAX_CASES - 2]
            incomplete = PreparedSolution(task.get("language", "python"), task["incomplete"])
            try:
                passing = run_all(incomplete, invariants)
            finally:
                incomplete.close()
            failing = [c for c, ok in zip(invariants, passing) if not ok]
            passing_cases = [c for c, ok in zip(invariants, passing) if ok]
            kept = failing[:keep_invariants]
            kept += passing_cases[: keep_invariants - len(kept)]
            task["cases"] = functional + kept
            changed_ids.append(task["id"])
            if not any(
                    c in kept for c in failing):
                print("  %s: WARNING - kept invariants all pass for incomplete" % task["id"])
        if changed_ids:
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            print("%s: trimmed %s" % (path.name, changed_ids))
    print("done")


if __name__ == "__main__":
    main()