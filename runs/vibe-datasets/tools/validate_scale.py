"""Validate the scale-up corpus (corpus2) and export aggregated files.

Checks per-row schema and provenance, enforces eval/train URL disjointness,
dedups near-identical prompts with MinHash/LSH (fast at 5000+ rows), and
exports design_train/design_eval/coding_tasks JSONL plus a report.

Usage: python3 validate_scale.py [--fail-below N]
Exit code 1 on structural failures.
"""

import argparse
import json
import random
import re
import sys
import zlib
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent.parent
CORPUS2 = RUN_DIR / "corpus2"
ASSIGN_DIR = CORPUS2 / "assignments"
AGENTS_DIR = CORPUS2 / "agents"
PHASE1_TRAIN = RUN_DIR / "corpus" / "design_train.jsonl"
PHASE1_EVAL = RUN_DIR / "corpus" / "design_eval.jsonl"
PHASE1_CODING = [RUN_DIR / "archive" / "batch.aU7kQv2m" / "coding_drafts.draft.jsonl",
                 RUN_DIR / "corpus" / "coding_drafts_2.jsonl",
                 CORPUS2 / "examples" / "multilang.jsonl"]

TOPICS = {
    "migrations and reconciliation", "multi-tenant authorization",
    "queues and backpressure", "caching and partitioning",
    "session delivery and fan-out", "observability and incident response",
    "API compatibility", "regional failover",
}
DIFFICULTIES = {"introductory", "intermediate", "advanced"}
PYTHON_SOURCE_IDS = {
    "synthetic-python-instruction-response-0002",
    "synthetic-python-instruction-response-0009",
    "synthetic-python-instruction-response-0010",
    "synthetic-python-instruction-response-0018",
}

failures = []


def fail(message):
    failures.append(message)


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            fail("%s line %d: invalid JSON (%s)" % (path, line_no, exc))
    return rows


def prompt_of(row):
    if "messages" in row:
        return row["messages"][0]["content"]
    return row.get("prompt", "")


# ---------------------------------------------------------------- MinHash


def shingles(text, width=4):
    words = text.casefold().split()
    return [zlib.crc32(" ".join(words[i:i + width]).encode()) & 0xFFFFFFFF
            for i in range(max(1, len(words) - width + 1))]


class MinHasher:
    def __init__(self, perms=64, seed=0):
        rng = random.Random(seed)
        self.a = [rng.randrange(1, (1 << 61) - 1) for _ in range(perms)]
        self.b = [rng.randrange(0, (1 << 61) - 1) for _ in range(perms)]
        self.p = (1 << 61) - 1

    def signature(self, text):
        values = shingles(text)
        return [min(((a * v + b) % self.p) & 0xFFFFFFFFFFFFFFFF
                    for v in values) for a, b in zip(self.a, self.b)]


def lsh_candidates(signatures, bands=16, rows=4):
    buckets = defaultdict(list)
    for index, sig in enumerate(signatures):
        for band in range(bands):
            key = (band, tuple(sig[band * rows:(band + 1) * rows]))
            buckets[key].append(index)
    candidates = set()
    for members in buckets.values():
        if len(members) > 1:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    candidates.add((members[i], members[j]))
    return candidates


def find_duplicates(rows):
    """Return indices of later rows too similar to an earlier row."""
    hasher = MinHasher()
    normalized = [" ".join(prompt_of(row).casefold().split()) for row in rows]
    signatures = [hasher.signature(text) for text in normalized]
    duplicates = set()
    for i, j in lsh_candidates(signatures):
        a, b = (i, j) if i < j else (j, i)
        if a in duplicates:
            continue
        if SequenceMatcher(None, normalized[a], normalized[b]).ratio() >= 0.85:
            duplicates.add(b)
    return duplicates


# ---------------------------------------------------------------- validation


def check_design(row, where, allowed_urls, kind, agent_urls):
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
    if not (isinstance(refs, list) and refs):
        fail("%s %s: source_urls must be a non-empty list" % (where, rid))
        return
    bad = [u for u in refs if u not in allowed_urls]
    if bad:
        fail("%s %s: URLs not in catalog: %s" % (where, rid, bad))
    if agent_urls is not None:
        outside = [u for u in refs if u not in agent_urls]
        if kind == "train" and outside:
            fail("%s %s: URLs outside assignment: %s" % (where, rid, outside))
        if kind == "eval" and (len(refs) != 1 or refs[0] not in agent_urls):
            fail("%s %s: eval must cite exactly one assigned primary" % (where, rid))
    if kind == "eval":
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
                    fail("%s %s: bad rubric criterion" % (where, rid))
        errors = row.get("disqualifying_errors")
        if not (isinstance(errors, list) and errors
                and all(isinstance(e, str) and e.strip() for e in errors)):
            fail("%s %s: disqualifying_errors must be non-empty" % (where, rid))
        if not (isinstance(row.get("prompt"), str) and row["prompt"].strip()):
            fail("%s %s: missing prompt" % (where, rid))
    else:
        messages = row.get("messages")
        if not (isinstance(messages, list) and len(messages) == 2
                and messages[0].get("role") == "user"
                and messages[1].get("role") == "assistant"
                and all(isinstance(m.get("content"), str) and m["content"].strip()
                        for m in messages)):
            fail("%s %s: messages must be user then assistant" % (where, rid))


def check_coding(row, where, assignment=None):
    rid = row.get("id", "<no id>")
    for field in ("id", "language", "source_id", "prompt", "reference", "incomplete"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            fail("%s %s: missing %s" % (where, rid, field))
            return
    if assignment is not None:
        if row["language"] != assignment["language"]:
            fail("%s %s: language %r != assignment %r" % (
                where, rid, row["language"], assignment["language"]))
        expected_sources = set(assignment["source_ids"])
        if expected_sources and row["source_id"] not in expected_sources:
            fail("%s %s: source_id %r not in assignment" % (
                where, rid, row["source_id"]))
    elif row["language"] == "python" and row["source_id"] not in PYTHON_SOURCE_IDS:
        fail("%s %s: python source_id must be one of the four scoped ids" % (where, rid))
    cases = row.get("cases")
    if not (isinstance(cases, list) and 4 <= len(cases) <= 8):
        fail("%s %s: cases must be 4-8" % (where, rid))
        return
    kinds = []
    for case in cases:
        if not (isinstance(case, dict) and set(case) == {"kind", "input", "expected"}):
            fail("%s %s: bad case keys %s" % (where, rid, sorted(case) if isinstance(case, dict) else type(case)))
            return
        kinds.append(case["kind"])
    if set(kinds) != {"functional", "invariant"} or min(
            kinds.count(k) for k in {"functional", "invariant"}) < 2:
        fail("%s %s: need >=2 functional and >=2 invariant cases" % (where, rid))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-below", type=int, default=0,
                        help="exit 1 if total rows below this")
    args = parser.parse_args()

    catalog_dir = RUN_DIR / "archive" / "batch.aU7kQv2m" / "inputs"
    catalogs = "\n".join(
        (catalog_dir / f"{name}.md").read_text()
        for name in ("REFERENCES", "ENGINEERING_BLOGS", "ROADMAP_RESOURCES"))
    allowed_urls = set(re.findall(r"https?://[^\s)>]+", catalogs))

    train_rows, eval_rows, coding_rows = [], [], []
    for row in load_jsonl(PHASE1_TRAIN):
        check_design(row, "phase1", allowed_urls, "train", None)
        train_rows.append(row)
    for row in load_jsonl(PHASE1_EVAL):
        check_design(row, "phase1", allowed_urls, "eval", None)
        eval_rows.append(row)
    for path in PHASE1_CODING:
        for row in load_jsonl(path):
            row.setdefault("language", "python")
            check_coding(row, "phase1", None)
            coding_rows.append(row)

    assignments = {}
    for path in sorted(ASSIGN_DIR.glob("*.json")):
        assignment = json.loads(path.read_text())
        assignments[assignment["agent"]] = assignment

    produced = defaultdict(int)
    for agent, assignment in sorted(assignments.items()):
        files = sorted(AGENTS_DIR.glob("%s_p*.jsonl" % agent))
        if not files:
            fail("%s: no output files found" % agent)
            continue
        rows = []
        for path in files:
            rows.extend(load_jsonl(path))
        produced[agent] = len(rows)
        if len(rows) > assignment["rows"]:
            fail("%s: wrote %d rows, assigned %d" % (agent, len(rows), assignment["rows"]))
        prefix = assignment["id_prefix"]
        for row in rows:
            if not str(row.get("id", "")).startswith(prefix):
                fail("%s %r: id lacks prefix %s" % (agent, row.get("id"), prefix))
        if assignment["role"] == "design_train":
            for row in rows:
                check_design(row, agent, allowed_urls, "train",
                             set(assignment["source_urls"]))
            train_rows.extend(rows)
        elif assignment["role"] == "design_eval":
            for row in rows:
                check_design(row, agent, allowed_urls, "eval",
                             set(assignment["source_urls"]))
            eval_rows.extend(rows)
        else:
            for row in rows:
                check_coding(row, agent, assignment)
            coding_rows.extend(rows)

    # Duplicate ids.
    ids = [r.get("id") for r in train_rows + eval_rows + coding_rows]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        fail("duplicate ids: %s" % dupes[:20])

    # Eval primary disjointness.
    train_urls = {u for r in train_rows for u in r.get("source_urls", [])}
    leaked = sorted({r["source_urls"][0] for r in eval_rows
                     if r.get("source_urls")} & train_urls)
    if leaked:
        fail("eval primaries cited in training: %s" % leaked)

    # Near-duplicate prompts (design + coding), keep earlier rows.
    all_rows = train_rows + eval_rows + coding_rows
    duplicates = find_duplicates(all_rows)
    drop_train = {i for i in duplicates if i < len(train_rows)}
    drop_eval = {i - len(train_rows) for i in duplicates
                 if len(train_rows) <= i < len(train_rows) + len(eval_rows)}
    drop_coding = {i - len(train_rows) - len(eval_rows) for i in duplicates
                    if i >= len(train_rows) + len(eval_rows)}
    if duplicates:
        print("Dropping %d near-duplicate rows (train=%d eval=%d coding=%d)" % (
            len(duplicates), len(drop_train), len(drop_eval), len(drop_coding)))
    train_rows = [r for i, r in enumerate(train_rows) if i not in drop_train]
    eval_rows = [r for i, r in enumerate(eval_rows) if i not in drop_eval]
    coding_rows = [r for i, r in enumerate(coding_rows) if i not in drop_coding]

    # Eval family disjointness with auto-rename in export.
    train_families = {r["scenario_family"].strip().casefold()
                      for r in train_rows}
    renamed = 0
    for row in eval_rows:
        family = row["scenario_family"].strip().casefold()
        if family in train_families:
            base = row["scenario_family"].strip()
            suffix = 2
            while ("%s-%d" % (base, suffix)).casefold() in train_families:
                suffix += 1
            row["scenario_family"] = "%s-%d" % (base, suffix)
            renamed += 1
    if renamed:
        print("Auto-renamed %d eval families colliding with training" % renamed)

    # Report.
    topic_counts, difficulty_counts, lang_counts = defaultdict(int), defaultdict(int), defaultdict(int)
    for row in train_rows:
        topic_counts[row["topic"]] += 1
        difficulty_counts[row["difficulty"]] += 1
    lang_counts = defaultdict(int)
    for row in coding_rows:
        lang_counts[row["language"]] += 1
    total = len(train_rows) + len(eval_rows) + len(coding_rows)
    print("Corpus2: %d train, %d eval, %d coding -> %d total rows" % (
        len(train_rows), len(eval_rows), len(coding_rows), total))
    print("Train topics: " + json.dumps(topic_counts, sort_keys=True))
    print("Train difficulty: " + json.dumps(difficulty_counts, sort_keys=True))
    print("Coding languages: " + json.dumps(lang_counts, sort_keys=True))
    shortfall = {agent: assignments[agent]["rows"] - produced[agent]
                 for agent in assignments
                 if produced[agent] < assignments[agent]["rows"]}
    if shortfall:
        print("Row shortfalls by agent: " + json.dumps(shortfall, sort_keys=True))

    report = {
        "total_rows": total,
        "design_train": len(train_rows),
        "design_eval": len(eval_rows),
        "coding_tasks": len(coding_rows),
        "coding_by_language": dict(lang_counts),
        "train_topics": dict(topic_counts),
        "train_difficulty": dict(difficulty_counts),
        "dropped_duplicates": len(duplicates),
        "renamed_eval_families": renamed,
        "url_coverage": {
            "cited": len(train_urls | {r["source_urls"][0] for r in eval_rows
                                       if r.get("source_urls")}),
            "catalog": len(allowed_urls),
        },
    }
    CORPUS2.mkdir(exist_ok=True)
    (CORPUS2 / "corpus_report.json").write_text(json.dumps(report, indent=2) + "\n")

    if failures:
        print("\nFAILURES (%d):" % len(failures))
        for message in failures[:60]:
            print(" - " + message)
        if len(failures) > 60:
            print(" ... and %d more" % (len(failures) - 60))
    else:
        (CORPUS2 / "design_train.jsonl").write_text("".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows))
        (CORPUS2 / "design_eval.jsonl").write_text("".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in eval_rows))
        (CORPUS2 / "coding_tasks.jsonl").write_text("".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in coding_rows))
        print("Exported design_train.jsonl, design_eval.jsonl, coding_tasks.jsonl")

    if failures:
        sys.exit(1)
    if args.fail_below and total < args.fail_below:
        print("Below target: %d < %d" % (total, args.fail_below))
        sys.exit(2)


if __name__ == "__main__":
    main()
