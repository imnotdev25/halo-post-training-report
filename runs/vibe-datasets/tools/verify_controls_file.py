"""Execute coding controls for a JSONL file of coding draft rows.

Usage: python3 verify_controls_file.py <path.jsonl>
Asserts: reference passes every case; incomplete passes all functional cases
and fails at least one invariant case. Exact JSON-literal comparison.
"""

import json
import sys
from pathlib import Path


def run_solution(source, case_input):
    namespace = {}
    exec(compile(source, "<solution>", "exec"), namespace)
    fresh = json.loads(json.dumps(case_input))
    try:
        result = namespace["solve"](fresh)
        return json.dumps(result, sort_keys=True, ensure_ascii=False), None
    except Exception as exc:  # noqa: BLE001 - crashes count as failures
        return None, "%s: %s" % (type(exc).__name__, exc)


def main():
    path = Path(sys.argv[1])
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    failures = []
    for row in rows:
        rid = row["id"]
        got, err = run_solution(row["reference"], {"probe": 1})
        if err:
            failures.append("%s reference crashes on trivial input: %s" % (rid, err))
        ref_ok = inc_ok_func = 0
        inc_failed_invariants = []
        functional = sum(1 for c in row["cases"] if c["kind"] == "functional")
        for index, case in enumerate(row["cases"]):
            expected = json.dumps(case["expected"], sort_keys=True, ensure_ascii=False)
            ref_got, ref_err = run_solution(row["reference"], case["input"])
            if ref_got != expected:
                failures.append("%s case %d: reference %s (expected %s)" % (
                    rid, index, "crashed: " + str(ref_err) if ref_err else ref_got, expected))
            else:
                ref_ok += 1
            inc_got, _inc_err = run_solution(row["incomplete"], case["input"])
            if case["kind"] == "functional":
                if inc_got != expected:
                    failures.append("%s case %d: incomplete fails functional case" % (rid, index))
                else:
                    inc_ok_func += 1
            elif inc_got != expected:
                inc_failed_invariants.append(index)
        if not inc_failed_invariants:
            failures.append("%s: incomplete passes every invariant case" % rid)
        print("%s: reference passes %d/%d; incomplete passes %d/%d functional, "
              "fails invariants %s" % (rid, ref_ok, len(row["cases"]), inc_ok_func,
                                       functional, inc_failed_invariants))
    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(" - " + failure)
        raise SystemExit(1)
    print("\nAll coding controls hold for %s." % path)


if __name__ == "__main__":
    main()
