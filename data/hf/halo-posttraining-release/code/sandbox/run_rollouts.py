"""Score rollout files against a coding task file (GRPO group scoring).

Rollout file: JSONL rows {"task_id": ..., "code": ..., "group": ...}.
Rows with the same (task_id, group) form one GRPO group; advantages are
computed within the group. Rows without a group are scored standalone.

Usage: python3 run_rollouts.py --tasks tasks.jsonl --rollouts rolls.jsonl
       --out rewards.jsonl [--languages ...] [--workers 4]
"""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import CodingRLEnv, load_tasks  # noqa: E402
from verify_all import LANG_ALIASES  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--languages", default="python,javascript,go,rust,sql")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    wanted = {LANG_ALIASES.get(tok, tok) for tok in args.languages.split(",")}
    tasks = {row["id"]: row for row in load_tasks(args.tasks)
             if row.get("language", "python") in wanted}
    env = CodingRLEnv(list(tasks.values()))

    rollouts = [json.loads(line) for line in
                Path(args.rollouts).read_text().splitlines() if line.strip()]
    groups = defaultdict(list)
    for index, roll in enumerate(rollouts):
        key = (roll.get("task_id"), roll.get("group", "solo-%d" % index))
        groups[key].append(index)

    def score_group(key):
        task_id, _ = key
        indices = groups[key]
        if task_id not in tasks:
            return {index: None for index in indices}
        result = env.run_group(task_id, [rollouts[i]["code"] for i in indices])
        return {index: rollout for index, rollout in zip(indices, result["rollouts"])}

    scored = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for mapping in pool.map(score_group, sorted(groups)):
            scored.update(mapping)

    with open(args.out, "w", encoding="utf-8") as handle:
        for index, roll in enumerate(rollouts):
            record = scored.get(index)
            row = {"task_id": roll.get("task_id"), "index": index,
                   "reward": None if record is None else record["reward"],
                   "advantage": None if record is None else record.get("advantage"),
                   "functional_pass_rate": None if record is None else record["functional_pass_rate"],
                   "invariant_pass_rate": None if record is None else record["invariant_pass_rate"]}
            handle.write(json.dumps(row) + "\n")
    valid = sum(1 for r in scored.values() if r is not None)
    print("Scored %d/%d rollouts across %d groups -> %s" % (
        valid, len(rollouts), len(groups), args.out))


if __name__ == "__main__":
    main()
