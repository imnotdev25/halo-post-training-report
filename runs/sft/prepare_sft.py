"""Prepare the two SFT configs in the Halo release without filtering review status."""

import hashlib
import json
from collections import Counter
from pathlib import Path

DESIGN = "data/design_sft.jsonl"
CODING = "data/synthetic_coding_sft.jsonl"
INPUTS = (DESIGN, CODING)


def serialize(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def coding_messages(row):
    response = row["response"]
    task_type = row["task_type"]
    instruction = row["instruction"]
    if task_type == "instruction_response":
        answer = response["reference_response"]
    elif task_type == "critique_fix":
        instruction += "\n\nCode to review:\n" + serialize(response["flawed_code"])
        answer = {key: response[key] for key in ("critique", "corrected_code")}
    elif task_type == "test_generation":
        instruction += "\n\nTest target:\n" + serialize(response["source_code_or_specification"])
        answer = {key: response[key] for key in ("generated_tests", "expected_outcomes")}
    elif task_type == "tool_use_trace":
        instruction += "\n\nSimulated repository context:\n" + serialize(response["repository_context"])
        answer = {key: response[key] for key in ("tool_actions", "tool_observations", "final_result")}
    else:
        raise ValueError(f"Unknown synthetic task type {task_type!r}")
    return [{"role": "user", "content": instruction}, {"role": "assistant", "content": serialize(answer)}]


def prepare(release_root, output_path):
    manifest = json.loads((release_root / "manifest.json").read_text())
    stats = {}
    seen = set()
    with output_path.open("x", encoding="utf-8") as output:
        for filename in INPUTS:
            payload = (release_root / filename).read_bytes()
            if hashlib.sha256(payload).hexdigest() != manifest["files"][filename]["sha256"]:
                raise ValueError(f"Release hash mismatch for {filename}")
            statuses = Counter()
            for line in payload.splitlines():
                row = json.loads(line)
                task_id = row["id"]
                if task_id in seen:
                    raise ValueError(f"Duplicate SFT task ID {task_id}")
                seen.add(task_id)
                messages = row["messages"] if filename == DESIGN else coding_messages(row)
                if [msg["role"] for msg in messages] != ["user", "assistant"] or any(
                    not isinstance(msg["content"], str) or not msg["content"].strip() for msg in messages
                ):
                    raise ValueError(f"Invalid SFT conversation {task_id}")
                output.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                statuses[row["status"]] += 1
            if sum(statuses.values()) != manifest["rows"][Path(filename).stem]:
                raise ValueError(f"Release row count mismatch for {filename}")
            stats[filename] = dict(statuses)
    return stats
