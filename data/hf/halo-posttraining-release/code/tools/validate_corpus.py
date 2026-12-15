"""Validate the multi-agent corpus and export aggregated files plus coverage report."""

import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent.parent
CATALOG_DIR = RUN_DIR / "archive" / "batch.aU7kQv2m" / "inputs"
CORPUS_DIR = RUN_DIR / "corpus"
BATCH1_DIR = RUN_DIR / "archive" / "batch.aU7kQv2m"

TOPICS = {
    "migrations and reconciliation", "multi-tenant authorization",
    "queues and backpressure", "caching and partitioning",
    "session delivery and fan-out", "observability and incident response",
    "API compatibility", "regional failover",
}
DIFFICULTIES = {"introductory", "intermediate", "advanced"}

failures = []


def fail(message):
    failures.append(message)


def load_jsonl(path):
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            fail("%s line %d: invalid JSON (%s)" % (path, line_no, exc))
    return rows


def check_design_row(row, allowed_urls, kind, where):
    rid = row.get("id", "<no id>")
    for field in ("id", "scenario_family", "topic", "difficulty"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            fail("%s %s: missing %s" % (where, rid, field))
            return
    if row["topic"] not in TOPICS:
        fail("%s %s: bad topic %r" % (where, rid, row["topic"]))
    if row["difficulty"] not in DIFFICULTIES:
        fail("%s %s: bad difficulty %r" % (where, rid, row["difficulty"]))
    refs = row.get("source_urls")
    if not (isinstance(refs, list) and refs
            and all(isinstance(u, str) and u in allowed_urls for u in refs)):
        fail("%s %s: source_urls must be a non-empty list of catalog URLs" % (where, rid))
        refs = refs if isinstance(refs, list) else []
    if kind == "eval":
        if not (isinstance(row.get("prompt"), str) and row["prompt"].strip()):
            fail("%s %s: missing prompt" % (where, rid))
        rubric = row.get("rubric")
        if not (isinstance(rubric, list) and 3 <= len(rubric) <= 5):
            fail("%s %s: rubric needs 3-5 criteria" % (where, rid))
        else:
            for criterion in rubric:
                if not (isinstance(criterion, dict)
                        and isinstance(criterion.get("criterion"), str)
                        and criterion["criterion"].strip()
                        and type(criterion.get("points")) is int
                        and criterion["points"] > 0):
                    fail("%s %s: bad rubric criterion %r" % (where, rid, criterion))
        errors = row.get("disqualifying_errors")
        if not (isinstance(errors, list) and errors
                and all(isinstance(e, str) and e.strip() for e in errors)):
            fail("%s %s: disqualifying_errors must be a non-empty list" % (where, rid))
        return row["prompt"], refs
    messages = row.get("messages")
    if not (isinstance(messages, list) and len(messages) == 2
            and all(isinstance(m, dict) and isinstance(m.get("content"), str)
                    and m["content"].strip() for m in messages)
            and messages[0].get("role") == "user"
            and messages[1].get("role") == "assistant"):
        fail("%s %s: messages must be one user and one assistant message" % (where, rid))
        return "", refs
    return messages[0]["content"], refs


def main():
    catalogs = "\n".join(
        (CATALOG_DIR / f"{name}.md").read_text()
        for name in ("REFERENCES", "ENGINEERING_BLOGS", "ROADMAP_RESOURCES"))
    allowed_urls = set(re.findall(r"https?://[^\s)>]+", catalogs))

    batch1_train = load_jsonl(BATCH1_DIR / "design_train.draft.jsonl")
    batch1_eval = load_jsonl(BATCH1_DIR / "design_eval.draft.jsonl")

    train_rows, eval_rows = [], []
    prompts = []  # (id, normalized prompt)

    for row in batch1_train:
        prompt, refs = check_design_row(row, allowed_urls, "train", "batch1")
        prompts.append((row.get("id"), " ".join(prompt.casefold().split())))
        train_rows.append((row, refs, "batch1"))
    for row in batch1_eval:
        prompt, refs = check_design_row(row, allowed_urls, "eval", "batch1")
        prompts.append((row.get("id"), " ".join(prompt.casefold().split())))
        eval_rows.append((row, refs, "batch1"))

    chunk_files = sorted((CORPUS_DIR / "chunks").glob("a*.json"))
    chunk_specs = {p.stem: json.loads(p.read_text()) for p in chunk_files}

    for agent_id, spec in chunk_specs.items():
        train_path = RUN_DIR / spec["train_file"]
        eval_path = RUN_DIR / spec["eval_file"]
        agent_train = load_jsonl(train_path) if train_path.exists() else []
        agent_eval = load_jsonl(eval_path) if eval_path.exists() else []
        chunk = set(spec["train_urls"])
        cited = set()
        id_prefix = spec["train_id_prefix"]
        eval_id_prefix = spec["eval_id_prefix"]
        expected_train = spec["train_rows"]
        expected_eval = len(spec["eval_tasks"])
        if len(agent_train) != expected_train:
            fail("%s: expected %d train rows, found %d" % (
                agent_id, expected_train, len(agent_train)))
        if len(agent_eval) != expected_eval:
            fail("%s: expected %d eval rows, found %d" % (
                agent_id, expected_eval, len(agent_eval)))
        for row in agent_train:
            if not str(row.get("id", "")).startswith(id_prefix):
                fail("%s: train id %r lacks prefix %s" % (agent_id, row.get("id"), id_prefix))
            prompt, refs = check_design_row(row, allowed_urls, "train", agent_id)
            bad = [u for u in refs if u not in chunk]
            if bad:
                fail("%s %s: train row cites URLs outside chunk: %s" % (
                    agent_id, row.get("id"), bad))
            cited.update(refs)
            prompts.append((row.get("id"), " ".join(prompt.casefold().split())))
            train_rows.append((row, refs, agent_id))
        missing = chunk - cited
        if missing:
            fail("%s: chunk URLs never cited: %s" % (agent_id, sorted(missing)))
        eval_primaries = [task["url"] for task in spec["eval_tasks"]]
        for task, row in zip(spec["eval_tasks"], agent_eval):
            if not str(row.get("id", "")).startswith(eval_id_prefix):
                fail("%s: eval id %r lacks prefix %s" % (
                    agent_id, row.get("id"), eval_id_prefix))
            if row.get("source_urls") != [task["url"]]:
                fail("%s %s: eval source_urls must be exactly [%s], got %r" % (
                    agent_id, row.get("id"), task["url"], row.get("source_urls")))
            if row.get("topic") != task["topic"]:
                fail("%s %s: eval topic %r != assigned %r" % (
                    agent_id, row.get("id"), row.get("topic"), task["topic"]))
            if row.get("difficulty") != task["difficulty"]:
                fail("%s %s: eval difficulty %r != assigned %r" % (
                    agent_id, row.get("id"), row.get("difficulty"), task["difficulty"]))
            prompt, refs = check_design_row(row, allowed_urls, "eval", agent_id)
            prompts.append((row.get("id"), " ".join(prompt.casefold().split())))
            eval_rows.append((row, refs, agent_id))
        _ = eval_primaries

    # Corpus-level checks.
    ids = [row.get("id") for row, _, _ in train_rows] + [row.get("id") for row, _, _ in eval_rows]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        fail("duplicate ids: %s" % dupes)
    train_families = {row["scenario_family"].strip().casefold() for row, _, _ in train_rows}
    eval_families = {row["scenario_family"].strip().casefold() for row, _, _ in eval_rows}
    overlap = train_families & eval_families
    if overlap:
        fail("scenario families used by both train and eval: %s" % sorted(overlap))
    train_urls = {u for row, refs, _ in train_rows for u in refs}
    eval_first = {row["source_urls"][0] for row, _, _ in eval_rows if row.get("source_urls")}
    leaked = train_urls & eval_first
    if leaked:
        fail("eval primary URLs also cited in training: %s" % sorted(leaked))
    for index, (rid, prompt) in enumerate(prompts):
        for earlier_id, earlier in prompts[:index]:
            if prompt and SequenceMatcher(None, prompt, earlier).ratio() >= 0.85:
                fail("prompts too similar: %s vs %s" % (rid, earlier_id))

    # Coverage report.
    covered = train_urls | {u for row, refs, _ in eval_rows for u in refs}
    uncovered = sorted(allowed_urls - covered)
    topic_counts = {}
    difficulty_counts = {}
    for row, _, _ in train_rows:
        topic_counts[row["topic"]] = topic_counts.get(row["topic"], 0) + 1
        difficulty_counts[row["difficulty"]] = difficulty_counts.get(row["difficulty"], 0) + 1
    eval_topic_counts = {}
    for row, _, _ in eval_rows:
        eval_topic_counts[row["topic"]] = eval_topic_counts.get(row["topic"], 0) + 1

    print("Corpus: %d train rows, %d eval rows, %d/%d catalog URLs covered" % (
        len(train_rows), len(eval_rows), len(covered), len(allowed_urls)))
    print("Train topics: " + json.dumps(topic_counts, sort_keys=True))
    print("Train difficulty: " + json.dumps(difficulty_counts, sort_keys=True))
    print("Eval topics: " + json.dumps(eval_topic_counts, sort_keys=True))
    if uncovered:
        print("Uncovered URLs (%d):" % len(uncovered))
        for url in uncovered:
            print("  " + url)

    if failures:
        print("\nFAILURES (%d):" % len(failures))
        for message in failures:
            print(" - " + message)
        sys.exit(1)

    # Export.
    CORPUS_DIR.mkdir(exist_ok=True)
    (CORPUS_DIR / "design_train.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row, _, _ in train_rows))
    (CORPUS_DIR / "design_eval.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row, _, _ in eval_rows))
    coverage = {
        "catalog_urls": len(allowed_urls),
        "covered_urls": len(covered),
        "uncovered_urls": uncovered,
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "train_topics": topic_counts,
        "train_difficulty": difficulty_counts,
        "eval_topics": eval_topic_counts,
        "train_sources": sorted(train_urls),
        "eval_primaries": sorted(eval_first),
    }
    (CORPUS_DIR / "coverage_report.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print("\nExported corpus/design_train.jsonl, corpus/design_eval.jsonl, "
          "corpus/coverage_report.json")
    print("Review grounding and solutions before training use.")


if __name__ == "__main__":
    main()