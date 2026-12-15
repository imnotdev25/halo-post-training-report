"""Check the first Vibe authoring batch and export review-only JSONL files."""

import ast
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path


COUNTS = {"design_train": 12, "design_eval": 4, "coding_drafts": 4}
DIFFICULTIES = {"introductory", "intermediate", "advanced"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(row, fields):
    for field in fields:
        require(isinstance(row.get(field), str) and bool(row[field].strip()), f"Missing {field}")


def validate_design(row, allowed_urls, evaluation):
    nonempty(row, ("scenario_family", "topic", "difficulty"))
    require(row["difficulty"] in DIFFICULTIES, "Unexpected difficulty")
    refs = row.get("source_urls")
    require(isinstance(refs, list) and bool(refs) and all(isinstance(u, str) and u in allowed_urls for u in refs),
            "Every example needs catalog provenance")
    if evaluation:
        nonempty(row, ("prompt",))
        rubric = row.get("rubric")
        require(isinstance(rubric, list) and 3 <= len(rubric) <= 5, "Expected three to five rubric criteria")
        for criterion in rubric:
            nonempty(criterion, ("criterion",))
            require(type(criterion.get("points")) is int and criterion["points"] > 0, "Invalid rubric points")
        errors = row.get("disqualifying_errors")
        require(isinstance(errors, list) and bool(errors) and all(isinstance(e, str) and e.strip() for e in errors),
                "Evaluation task needs explicit disqualifying errors")
        return row["prompt"]

    messages = row.get("messages")
    require(isinstance(messages, list) and len(messages) == 2, "Expected user and assistant messages")
    for message, role in zip(messages, ("user", "assistant"), strict=True):
        nonempty(message, ("content",))
        require(message.get("role") == role, f"Expected {role} message")
    return messages[0]["content"]


def validate_coding(row, source_ids):
    nonempty(row, ("source_id", "prompt", "reference", "incomplete"))
    require(row["source_id"] in source_ids, "Unknown coding source ID")
    for field in ("reference", "incomplete"):
        tree = ast.parse(row[field])
        require(any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body),
                f"{field} must define solve()")
    cases = row.get("cases")
    require(isinstance(cases, list) and 4 <= len(cases) <= 8, "Expected four to eight cases")
    for case in cases:
        require(isinstance(case, dict) and set(case) == {"kind", "input", "expected"}, "Invalid coding case")
    kinds = [case["kind"] for case in cases]
    require(set(kinds) == {"functional", "invariant"} and min(kinds.count(kind) for kind in kinds) >= 2,
            "Expected at least two cases of each kind")
    return row["prompt"]


def check_batch(run_dir):
    reply = (run_dir / "reply.txt").read_text().strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", reply, re.DOTALL)
    batch = json.loads(fenced[1] if fenced else reply)
    require(isinstance(batch, dict) and set(batch) == {*COUNTS, "notes"}, "Unexpected response keys")
    catalogs = [run_dir / "inputs" / f"{name}.md" for name in ("REFERENCES", "ENGINEERING_BLOGS", "ROADMAP_RESOURCES")]
    allowed_urls = set(re.findall(r"https?://[^\s)>]+", "\n".join(p.read_text() for p in catalogs)))
    source_ids = set(re.findall(r"synthetic-python-instruction-response-\d+",
                                (run_dir / "inputs/SOURCE_ROLES.md").read_text()))
    ids, prompts = set(), []
    for name, expected_count in COUNTS.items():
        rows = batch[name]
        require(isinstance(rows, list) and len(rows) == expected_count, f"{name} needs {expected_count} rows")
        for row in rows:
            require(isinstance(row, dict), "Every row must be an object")
            nonempty(row, ("id",))
            require(row["id"] not in ids, f"Duplicate row ID {row['id']}")
            ids.add(row["id"])
            prompt = (validate_coding(row, source_ids) if name == "coding_drafts"
                      else validate_design(row, allowed_urls, name == "design_eval"))
            prompts.append(" ".join(prompt.casefold().split()))

    train, evaluate = batch["design_train"], batch["design_eval"]
    require(len({row["topic"].casefold() for row in train + evaluate}) >= 6, "Expected six topics")
    for field in ("scenario_family", "source_urls"):
        if field == "scenario_family":
            train_set = {row[field].strip().casefold() for row in train}
            eval_set = {row[field].strip().casefold() for row in evaluate}
        else:
            train_set = {url for row in train for url in row[field]}
            eval_set = {row[field][0] for row in evaluate}
        require(train_set.isdisjoint(eval_set), f"Training/evaluation overlap in {field}")
    require(all(SequenceMatcher(None, prompt, earlier).ratio() < .85
                for index, prompt in enumerate(prompts) for earlier in prompts[:index]), "Duplicate prompts")
    for name, rows in ((key, batch[key]) for key in COUNTS):
        (run_dir / f"{name}.draft.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print("Wrote 12 system-design training drafts, 4 evaluation drafts and 4 coding drafts.")
    print("Review grounding and solutions, then run coding controls in isolated sandboxes before training.")


if __name__ == "__main__":
    check_batch(Path(sys.argv[1]))
