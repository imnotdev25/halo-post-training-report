"""Build the private distillation candidate pool from original Halo tasks."""

import argparse
import ast
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from rewards import candidate_source, validate_pack
from teacher_doc_tasks import DOC_TASKS
from teacher_repo import render_prompt, repository_contract

HERE = Path(__file__).resolve().parent
DEFAULT_RELEASE = HERE.parents[1] / "data/hf/halo-posttraining-release"
UNSUITABLE = re.compile(
    r"\b(?:exploit(?:s|ation)?|payload delivery|shellcode|credential theft|privilege escalation|"
    r"reverse shell|malware|penetration test|bypass authentication)\b", re.I,
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def normalized(text):
    return " ".join(text.casefold().split())


def candidates(release):
    pilot = [{**row, "track": "defensive" if row["id"].startswith("sft-") else "general",
              "source_status": "pilot"} for row in rows(HERE / "teacher-pilot-tasks.jsonl")]
    found = {row["id"]: row for row in [*pilot, *DOC_TASKS]}
    seen = {normalized(row["prompt"]) for row in found.values()}
    files = {path.stem: path for path in (release / "raw/drafts").rglob("*.json")}
    rejected = Counter()
    sources = [("coding_grpo_prompts", "general"), ("defensive_grpo_prompts", "defensive")]
    holdout = {normalized(row["prompt"]) for row in rows(release / "data/design_eval_prompts.jsonl")}
    for filename, _ in sources:
        holdout.update(normalized(row["prompt"]) for row in rows(release / f"data/{filename}.jsonl")
                       if row["status"] in {"hold", "held"})
    if seen & holdout:
        raise ValueError("A bundled teacher task overlaps a local holdout")
    for filename, source_track in sources:
        for row in rows(release / f"data/{filename}.jsonl"):
            tid, prompt = row["id"], row["prompt"]
            key = normalized(prompt)
            if row["language"] != "python" or key in holdout or tid in found or key in seen:
                continue
            if UNSUITABLE.search(prompt) or not files.get(tid):
                rejected["scope_or_missing_draft"] += 1
                continue
            draft = json.loads(files[tid].read_text())
            if draft["prompt"] != prompt:
                rejected["prompt_mismatch"] += 1
                continue
            track = source_track
            try:
                validate_pack([draft])
                if repo := draft.get("repo"):
                    repository_contract(repo)
                    if repo["files"][repo["editable"][0]].strip() == draft["reference"].strip():
                        raise ValueError("The starter already contains the reference")
                    for control in ("reference", "incomplete"):
                        ast.parse(draft[control])
                    if track == "general":
                        track = "repository"
                elif not all(candidate_source(draft[control]) for control in ("reference", "incomplete")):
                    raise ValueError("Invalid solve controls")
                if len(render_prompt(draft)) > 6_500 or UNSUITABLE.search(render_prompt(draft)):
                    raise ValueError("Prompt size or scope")
            except (TypeError, KeyError, SyntaxError, ValueError):
                rejected["unsupported_controls_or_fixture"] += 1
                continue
            found[tid] = {**draft, "track": track, "source_status": row["status"]}
            seen.add(key)
    return found, rejected


def build(release, limit):
    pool, rejected = candidates(release)
    preferred = {"accepted", "original", "pilot"}
    randomizer = random.Random(17)
    buckets = {}
    for track in ("general", "repository", "defensive", "documentation"):
        bucket = [row for row in pool.values() if row["track"] == track]
        randomizer.shuffle(bucket)
        bucket.sort(key=lambda row: row["source_status"] not in preferred)
        buckets[track] = iter(bucket)
    selected = []
    # Round-robin across tracks so each saved checkpoint exposes the mix.
    while buckets and len(selected) < limit:
        for track in list(buckets):
            row = next(buckets[track], None)
            if row is None:
                del buckets[track]
            else:
                selected.append(row)
                if len(selected) == limit:
                    break
    if len(selected) < limit:
        raise ValueError(f"Requested {limit} tasks, found only {len(selected)}: {rejected}")
    return validate_pack(selected), rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=680)
    args = parser.parse_args()
    if args.tasks < 1:
        parser.error("--tasks must be positive")
    pack, rejected = build(args.release, args.tasks)
    data = "".join(json.dumps(row) + "\n" for row in pack).encode()
    args.output.write_bytes(data)
    print(json.dumps({"tasks": len(pack), "tracks": Counter(row["track"] for row in pack),
                      "source_status": Counter(row["source_status"] for row in pack),
                      "excluded": rejected, "sha256": hashlib.sha256(data).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
