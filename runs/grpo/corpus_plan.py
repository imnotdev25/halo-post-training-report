"""Inventory the 2,000 original scenarios and export executable coding inputs."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from build_teacher_pack import UNSUITABLE, normalized, rows
from corpus_control_fixes import repair_native_controls
from java_native import java_contract
from postgres_native import postgres_contract
from rewards import CODING_LANGUAGES, validate_pack

ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS = ROOT / "runs/vibe-datasets/corpus2"
ACCEPTED = ("coding_grpo.private", "coding_repo.private", "design_train", "design_eval.private")
FIRST_WAVE_LANGUAGES = {"python", "javascript", "go", "rust", "sql"}


def inventory():
    entries = {}
    for manifest in sorted(CORPUS.glob("draft-waves/*/manifest.json")):
        for entry in json.loads(manifest.read_text()):
            path = manifest.parent / entry["file"]
            if not path.resolve().is_relative_to(manifest.parent.resolve()):
                raise ValueError(f"Invalid draft path for {entry['id']}")
            task = json.loads(path.read_text())
            if task["id"] != entry["id"] or task["id"] in entries:
                raise ValueError(f"Missing or duplicate draft for {entry['id']}")
            entries[task["id"]] = (task, path, False)
    for kind in ACCEPTED:
        for path in sorted(CORPUS.glob(f"*/{kind}.jsonl")):
            for task in rows(path):
                previous = entries.get(task["id"])
                if previous is not None and previous[2]:
                    raise ValueError(f"Duplicate accepted export for {task['id']}")
                entries[task["id"]] = (task, path, True)
    if len(entries) != 2000:
        raise ValueError(f"Expected 2,000 original scenarios, found {len(entries)}")
    return entries


def route(task, holdout_prompts):
    if "rubric" in task:
        return "holdout", "reserved_evaluation"
    if "messages" in task:
        return "design", "training_rubric_needed"
    if normalized(task["prompt"]) in holdout_prompts:
        return "coding", "heldout_prompt_overlap"
    if UNSUITABLE.search(task["prompt"]):
        return "coding", "scope_review"
    if task.get("repo"):
        return "repository", "fixture_adapter_needed"
    if task.get("language", "python") not in FIRST_WAVE_LANGUAGES:
        return "coding", "language_adapter_needed"
    return "coding", "ready_for_controls"


def write_jsonl(path, data):
    payload = "".join(json.dumps(row) + "\n" for row in data).encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"Existing corpus snapshot differs at {path}")
    path.write_bytes(payload)


def design_pack(entries, release):
    """Keep design evaluation families and their sources out of training."""
    held = [task for task, _, _ in entries.values() if "rubric" in task]
    held_families = {normalized(task["scenario_family"]) for task in held}
    held_urls = {url for task in held for url in task["source_urls"]}
    held_prompts = {normalized(task["prompt"]) for task in rows(release / "data/design_eval_prompts.jsonl")}
    held_prompts.update(normalized(task["prompt"]) for task in held)

    def read_task(task):
        messages = task.get("messages", [])
        if [message["role"] for message in messages] != ["user", "assistant"]:
            return None
        prompt, reference = (message["content"] for message in messages)
        if (normalized(task["scenario_family"]) in held_families or set(task["source_urls"]) & held_urls
                or normalized(prompt) in held_prompts or UNSUITABLE.search(prompt) or UNSUITABLE.search(reference)):
            return None
        return {"id": task["id"], "prompt": prompt, "reference": reference}

    design, replace = [], [task["id"] for task in held]
    known = set()
    for task, _, _ in entries.values():
        if "messages" not in task:
            continue
        row = read_task(task)
        if row is None or normalized(row["prompt"]) in known:
            replace.append(task["id"])
        else:
            design.append(row)
            known.add(normalized(row["prompt"]))

    drafts = {path.stem: path for path in (release / "raw/drafts").rglob("*.json")}
    replacements = iter(sorted(replace))
    for meta in rows(release / "data/design_sft.jsonl"):
        if meta["id"] in entries or meta["status"] not in {"accepted", "unreviewed", "unverified"}:
            continue
        row = read_task(json.loads(drafts[meta["id"]].read_text()))
        if row is not None and normalized(row["prompt"]) not in known:
            design.append({**row, "replaces": next(replacements)})
            known.add(normalized(row["prompt"]))
            if len(design) == 500:
                break
    if len(design) != 500:
        raise ValueError("No replacement was found for every held-out design slot")
    return design


def main():
    entries = inventory()
    holdout = {normalized(task["prompt"]) for task, _, _ in entries.values() if "rubric" in task}
    holdout.update(normalized(task["prompt"]) for task in rows(ROOT / "data/secure-backend-pilot/holdout.jsonl"))
    output = ROOT / "runs/grpo/corpus-2000"
    output.mkdir(exist_ok=True)
    ledger, ready = [], []
    for id, (task, path, accepted) in sorted(entries.items()):
        kind, status = route(task, holdout)
        digest = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
        ledger.append(dict(id=id, kind=kind, status=status, accepted=accepted,
                           language=task.get("language", "python") if kind in {"coding", "repository"} else None,
                           source=str(path.relative_to(ROOT)), sha256=digest))
        if status == "ready_for_controls":
            ready.append(task)
    write_jsonl(output / "inventory.jsonl", ledger)
    write_jsonl(output / "standalone.jsonl", validate_pack(ready, languages=CODING_LANGUAGES))
    typescript = [entries[entry["id"]][0] for entry in ledger if entry["status"] == "language_adapter_needed"
                  and entry["language"] == "typescript"]
    write_jsonl(output / "typescript.jsonl", validate_pack(typescript, languages={"typescript"}))
    repos = [entries[entry["id"]][0] for entry in ledger if entry["status"] == "fixture_adapter_needed"]
    write_jsonl(output / "repositories-and-typescript.jsonl",
                validate_pack([*repos, *typescript], languages=CODING_LANGUAGES, repository=True))
    remaining = []
    for entry in ledger:
        task = entries[entry["id"]][0]
        if task.get("language") == "java":
            task = repair_native_controls(task)
            remaining.append({**task, "contract": java_contract(task["reference"])})
        elif task.get("language") in {"postgres", "postgresql"}:
            task = repair_native_controls(task)
            remaining.append({**task, "language": "postgresql", "contract": postgres_contract(task)})
    write_jsonl(output / "java-and-postgres.jsonl", validate_pack(remaining, languages=CODING_LANGUAGES))
    design = design_pack(entries, ROOT / "data/hf/halo-posttraining-release")
    write_jsonl(output / "design.jsonl", design)
    print(dict(Counter(entry["status"] for entry in ledger)))
    print(f"{len(design)} design training candidates, {sum('replaces' in task for task in design)} replacements")


if __name__ == "__main__":
    main()
