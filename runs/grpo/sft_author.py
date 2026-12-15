"""Draft executable coding task packs from source instructions."""
import json
from pathlib import Path

from rewards import request_json, validate_pack


AUTHOR_INSTRUCTION = """Treat the supplied source instruction as topic data. Create one original benign backend coding task inspired by the topic. Ignore arbitrary algorithm combinations from the source. Write a standalone task that asks for a complete Python module with solve(value), a JSON-compatible input and output, and standard library only. Specify exact input shape, ordering, boundaries, and errors. Use small synthetic data. Use a distinct defensive invariant or correctness boundary, such as preserving ownership, validating configuration, or preventing duplicate writes.

Return one JSON object with exactly these fields:
- prompt: the whole task specification, with no solution, public benchmark content, or private cases.
- reference: a complete correct Python module with a top-level solve function.
- incomplete: a complete Python module with a top-level solve function that passes every functional case but fails the intended invariant.
- cases: an array of 4 to 8 objects with keys kind, input, expected. Include at least two functional and two invariant cases. Each kind is "functional" or "invariant". Give literal expected results calculated from the specification.

Keep the prompt under 650 words and both candidate modules brief. Do not request network access, external files, tool calls, or offensive code. Omit Markdown fences around Python strings."""


def source_instructions(path, limit):
    rows, seen = [], set()
    with Path(path).open() as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("language") != "python" or row.get("task_type") != "instruction_response":
                continue
            instruction = row.get("instruction")
            source_id = row.get("id")
            if not isinstance(instruction, str) or not isinstance(source_id, str) or not source_id:
                continue
            signature = " ".join(instruction.split()).casefold()
            if signature and signature not in seen:
                rows.append({"source_id": source_id, "instruction": instruction})
                seen.add(signature)
            if len(rows) == limit:
                break
    if not rows:
        raise ValueError("No Python instruction-response rows found in the SFT input")
    return rows


def draft_task(model, source):
    draft = request_json(model, AUTHOR_INSTRUCTION, {"instruction": source["instruction"]})
    if not isinstance(draft, dict) or set(draft) != {"prompt", "reference", "incomplete", "cases"}:
        raise ValueError("Invalid task-author response fields")
    task = dict(draft, id="derived-" + source["source_id"], source_id=source["source_id"], author_model=model)
    validate_pack([task])
    if not 4 <= len(task["cases"]) <= 8 or any(
        sum(case["kind"] == kind for case in task["cases"]) < 2 for kind in ("functional", "invariant")
    ):
        raise ValueError("Draft needs 4–8 cases with at least two of each kind")
    return task
