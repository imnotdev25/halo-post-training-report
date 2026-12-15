"""Execute the coding reference and incomplete controls against every case.

Asserts per BRIEF.md: the reference passes every case; the incomplete solution
passes all functional cases and fails at least one invariant case. Comparisons
are exact JSON-literal matches (JSON distinguishes true from 1).
"""

import json
from pathlib import Path

BATCH_DIR = Path(__file__).resolve().parent.parent / "archive" / "batch.aU7kQv2m"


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
    batch = json.loads((BATCH_DIR / "reply.txt").read_text())
    failures = []
    for row in batch["coding_drafts"]:
        rid = row["id"]
        # The reference must tolerate arbitrary malformed input; the incomplete
        # control is intentionally weaker and only owes functional-case passes.
        got, err = run_solution(row["reference"], {"probe": 1})
        if err:
            failures.append("%s reference crashes on trivial input: %s" % (rid, err))
        ref_ok = inc_ok_func = 0
        inc_failed_invariants = []
        for index, case in enumerate(row["cases"]):
            expected = json.dumps(case["expected"], sort_keys=True, ensure_ascii=False)
            ref_got, ref_err = run_solution(row["reference"], case["input"])
            if ref_got != expected:
                failures.append("%s case %d: reference %s (expected %s)" % (
                    rid, index, "crashed: " + str(ref_err) if ref_err else ref_got, expected))
            else:
                ref_ok += 1
            inc_got, inc_err = run_solution(row["incomplete"], case["input"])
            inc_pass = inc_got == expected
            if case["kind"] == "functional":
                if not inc_pass:
                    failures.append("%s case %d: incomplete fails functional case (%s)" % (
                        rid, index, "crashed: " + str(inc_err) if inc_err else inc_got))
                else:
                    inc_ok_func += 1
            elif not inc_pass:
                inc_failed_invariants.append(index)
        if not inc_failed_invariants:
            failures.append("%s: incomplete passes every invariant case" % rid)
        print("%s: reference passes %d/%d cases; incomplete passes %d/%d functional, "
              "fails invariant cases %s" % (
                  rid, ref_ok, len(row["cases"]), inc_ok_func,
                  sum(1 for c in row["cases"] if c["kind"] == "functional"),
                  inc_failed_invariants))
    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(" - " + failure)
        raise SystemExit(1)
    print("\nAll coding controls hold.")


if __name__ == "__main__":
    main()