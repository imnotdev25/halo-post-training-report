"""Repair float/int literal mismatches in failing rust tasks.

For each listed task: for every case, run the reference; if parsed(actual) ==
parsed(expected) but canonical JSON differs (e.g. 250 vs 250.0), replace the
expected literal with the reference's output. Then re-verify the full control
set (reference passes all; incomplete passes all functional, fails >=1
invariant). Writes fixed rows back into their part files.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sandbox"))
from env import PreparedSolution  # noqa: E402

RUN_DIR = Path(__file__).resolve().parent.parent
AGENTS = RUN_DIR / "corpus2" / "agents"
FAILING = ["s2c-c007-03", "s2c-c007-04", "s2c-c007-05",
           "s2c-c007-12", "s2c-c007-17", "s2c-c007-18"]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def fix_task(task):
    changed = []
    solution = PreparedSolution("rust", task["reference"])
    try:
        for index, case in enumerate(task["cases"]):
            output, error, _ = solution.run_case(case["input"])
            if error is not None:
                print("  case %d: reference error %s" % (index, error))
                continue
            actual = json.loads(output)
            if actual == case["expected"] and canonical(actual) != canonical(case["expected"]):
                changed.append((index, canonical(case["expected"]), canonical(actual)))
                case["expected"] = actual
            elif canonical(actual) != canonical(case["expected"]):
                print("  case %d: SEMANTIC mismatch, expected %s actual %s"
                      % (index, canonical(case["expected"])[:120], output[:120]))
    finally:
        solution.close()
    return changed


def controls_hold(task):
    ref = PreparedSolution("rust", task["reference"])
    try:
        for case in task["cases"]:
            out, err, _ = ref.run_case(case["input"])
            if err is not None or out != canonical(case["expected"]):
                return "reference fails case"
    finally:
        ref.close()
    inc = PreparedSolution("rust", task["incomplete"])
    try:
        failed_invariant = False
        for case in task["cases"]:
            out, err, _ = inc.run_case(case["input"])
            passed = err is None and out == canonical(case["expected"])
            if case["kind"] == "functional" and not passed:
                return "incomplete fails functional case"
            if case["kind"] == "invariant" and not passed:
                failed_invariant = True
    finally:
        inc.close()
    if not failed_invariant:
        return "incomplete passes every invariant"
    return "OK"


def main():
    files = sorted(AGENTS.glob("c007_p*.jsonl"))
    rows_by_file = {}
    for path in files:
        rows_by_file[path] = [json.loads(line)
                              for line in path.read_text().splitlines() if line.strip()]
    targets = {row["id"]: row
               for rows in rows_by_file.values() for row in rows}
    for task_id in FAILING:
        task = targets.get(task_id)
        if task is None:
            print("%s: NOT FOUND" % task_id)
            continue
        print("%s:" % task_id)
        changed = fix_task(task)
        for index, old, new in changed:
            print("  case %d: %s -> %s" % (index, old[:80], new[:80]))
        verdict = controls_hold(task)
        print("  controls: %s" % verdict)
    for path, rows in rows_by_file.items():
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("Part files rewritten.")


if __name__ == "__main__":
    main()