"""Verify coding task files: reference passes all cases; incomplete passes
all functional cases and fails at least one invariant case.

Usage: python3 verify_all.py --tasks tasks.jsonl [--languages py,js,go,rust,sql]
       [--workers 4] [--max-tasks N] [--stop-after-failures 20]
Rows without a `language` field are treated as python.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import evaluate_solution, load_tasks  # noqa: E402

LANG_ALIASES = {"py": "python", "js": "javascript", "sql": "sql",
                "go": "go", "rust": "rust", "python": "python",
                "javascript": "javascript"}


def verify_row(task, backend="local"):
    problems = []
    reference = evaluate_solution(task, task["reference"], backend=backend)
    if reference["functional_pass_rate"] != 1.0 or reference["invariant_pass_rate"] != 1.0:
        problems.append("reference fails cases: " + json.dumps(
            [c for c in reference["per_case"] if not c["passed"]])[:600])
    incomplete = evaluate_solution(task, task["incomplete"], backend=backend)
    if incomplete["functional_pass_rate"] != 1.0:
        problems.append("incomplete fails a functional case: " + json.dumps(
            [c for c in incomplete["per_case"]
             if c["kind"] == "functional" and not c["passed"]])[:400])
    if incomplete["invariant_pass_rate"] == 1.0:
        problems.append("incomplete passes every invariant case")
    return task["id"], task.get("language", "python"), problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--languages", default="python,javascript,go,rust,sql")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--backend", default="local", choices=["local", "daytona"])
    args = parser.parse_args()

    wanted = {LANG_ALIASES.get(tok, tok) for tok in args.languages.split(",")}
    tasks = [row for row in load_tasks(args.tasks)
             if row.get("language", "python") in wanted]
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    print("Verifying %d tasks for %s with %d workers..." % (
        len(tasks), sorted(wanted), args.workers))

    failures = []
    started = time.time()
    if args.backend == "daytona":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from backends import daytona_available
        if not daytona_available():
            print("Daytona CLI not authenticated; run `daytona login` or set DAYTONA_API_KEY.")
            raise SystemExit(1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, (task_id, language, problems) in enumerate(
                pool.map(lambda t: verify_row(t, backend=args.backend), tasks), 1):
            if problems:
                failures.append({"id": task_id, "language": language,
                                 "problems": problems})
                print("[%d/%d] FAIL %s (%s)" % (
                    count, len(tasks), task_id, language))
                for problem in problems:
                    print("    - " + problem)
            elif count % 25 == 0 or count == len(tasks):
                print("[%d/%d] ok (%.0fs elapsed)" % (
                    count, len(tasks), time.time() - started))
    print("\n%d/%d tasks verified, %d failed (%.0fs total)" % (
        len(tasks) - len(failures), len(tasks), len(failures),
        time.time() - started))
    if failures:
        out = Path(args.tasks).with_suffix(".verify_failures.json")
        out.write_text(json.dumps(failures, indent=2) + "\n")
        print("Failure details written to " + str(out))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
