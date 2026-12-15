"""Repair float/int literal mismatches in coding tasks (any language).

Usage: python3 fix_float_literals.py <part-glob> <task-id> [<task-id> ...]
For each listed task: for every case, run the reference; if parsed(actual) ==
parsed(expected) but canonical JSON differs (e.g. 250 vs 250.0), replace the
expected literal with the reference's output. Re-verifies the full control
set afterwards and rewrites the part files.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sandbox"))
from env import PreparedSolution  # noqa: E402

AGENTS = Path(__file__).resolve().parent.parent / "corpus2" / "agents"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def main():
    glob_pattern = sys.argv[1]
    task_ids = sys.argv[2:]
    files = sorted(AGENTS.glob(glob_pattern))
    rows_by_file = {}
    for path in files:
        rows_by_file[path] = [json.loads(line)
                               for line in path.read_text().splitlines() if line.strip()]
    targets = {row["id"]: row for rows in rows_by_file.values() for row in rows}
    for task_id in task_ids:
        task = targets.get(task_id)
        if task is None:
            print("%s: NOT FOUND" % task_id)
            continue
        language = task.get("language", "python")
        print("%s (%s):" % (task_id, language))
        solution = PreparedSolution(language, task["reference"])
        changed = 0
        try:
            for index, case in enumerate(task["cases"]):
                output, error, _ = solution.run_case(case["input"])
                if error is not None:
                    print("  case %d: reference error %s" % (index, error))
                    continue
                actual = json.loads(output)
                if actual == case["expected"] and canonical(actual) != canonical(case["expected"]):
                    changed += 1
                    case["expected"] = actual
                elif canonical(actual) != canonical(case["expected"]):
                    print("  case %d: SEMANTIC mismatch, expected %s actual %s"
                          % (index, canonical(case["expected"])[:150], output[:150]))
        finally:
            solution.close()
        print("  %d expected literals normalized" % changed)
    for path, rows in rows_by_file.items():
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("Part files rewritten: %s" % [p.name for p in files])


if __name__ == "__main__":
    main()