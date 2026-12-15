#!/usr/bin/env python3
"""Build the canonical Hugging Face release folder for the Halo post-training data.

Layout:

    data/hf/halo-posttraining-release/
        README.md                          HF dataset card with YAML configs
        manifest.json                      sha256 + row counts per file
        data/<type>.jsonl                  one file per dataset type; accepted and
                                           unverified rows live together, told apart
                                           by the `status` field
        raw/drafts/<id>.json               full draft per row (reference, cases,
                                           rubric) so the datasets can be rebuilt
        raw/instructions/                  agent briefs and specs used to author
        reproduction/source-and-review.jsonl
        reproduction/build_release.py

Usage (from runs/vibe-datasets):
    python3 tools/build_release.py            # write the release folder
    python3 tools/build_release.py --check   # verify an existing folder byte for byte
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "corpus2" / "consolidated-review"
DEST = ROOT.parent.parent / "data" / "hf" / "halo-posttraining-release"
LEDGERS = (
    "batch-01-verdicts.json",
    "original-wave-01-verdicts.json",
    "original-wave-01-recovery.json",
    "fast-wave-01-verdicts.json",
    "fast-wave-02-verdicts.json",
    "fast-recovery-verdicts.json",
)
# accepted source file -> release dataset
SOURCES = {
    "coding_grpo.private": "coding_grpo_prompts",
    "design_train": "design_sft",
    "design_eval.private": "design_eval_prompts",
}
# editorial track -> release dataset
TRACKS = {
    "general coding": "coding_grpo_prompts",
    "defensive cybersecurity": "defensive_grpo_prompts",
    "system design": "design_sft",
}
# datasets whose rows carry a language field
CODING = {"coding_grpo_prompts", "defensive_grpo_prompts"}
# agent instructions copied into raw/instructions/
INSTRUCTIONS = [
    "BRIEF.md",
    "EVIDENCE.md",
    "SOURCE_ROLES.md",
    "corpus2/AUTHORING_SPEC.md",
    "corpus2/REVIEW_SPEC.md",
    "corpus2/LEARNING.md",
    "corpus2/CLI_TRAINING.md",
    "sandbox/contracts.md",
]
CREDENTIALS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bhf_[A-Za-z0-9]{25,}\b|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{25,}\b|\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b"
)

# Scale-up corpus (waves 1-6): worker part files plus the aggregated exports.
SCALEUP_FILES = [
    "corpus2/design_train.jsonl",
    "corpus2/design_eval.jsonl",
    "corpus2/coding_tasks.jsonl",
    "corpus2/wave1_coding.jsonl",
]
# Legacy stage-1 corpus and its audit manifest.
LEGACY_FILES = ["corpus/design_train.jsonl", "corpus/design_eval.jsonl", "corpus/coding_drafts.jsonl"]
LEGACY_MANIFEST = "corpus2/legacy-audit/promotion-manifest.json"
LEGACY_STATUS = {"pending_promotion_checks": "held", "flagged": "held"}
# Drafts withheld in per-batch pending/ folders (Docker drafts, unresolved design drafts).
PENDING_GLOB = "corpus2/*/pending/**/*.jsonl"
# Synthetic coding SFT package (data/sft): merged into one dataset, never reviewed.
SFT_DIR = ROOT.parents[1] / "data" / "sft"
SFT_FILES = [
    "synthetic_coding_dataset_package_python_synthetic_post_training.jsonl",
    "synthetic_coding_dataset_package_rust_synthetic_post_training.jsonl",
    "synthetic_coding_dataset_package_typescript_synthetic_post_training.jsonl",
]
SFT_SCHEMA = "synthetic_coding_dataset_package_synthetic_coding_post_training.schema.json"
# Utility code shipped alongside the data so the datasets can be graded and rebuilt.
# (dir, files) pairs copied under code/; push/verify and one-shot migration scripts stay local.
CODE_DIRS = {
    "sandbox": [
        "README.md",
        "contracts.md",
        "env.py",
        "backends.py",
        "run_rollouts.py",
        "verify_all.py",
        "runners/run_node_driver.js",
        "runners/run_python.py",
        "runners/run_sql.py",
        "support/rust_json.rs",
        "images/halo-verifier/Dockerfile",
        "images/halo-verifier/smoke.sh",
        "images/halo-verifier/README.md",
    ],
    "tools": [
        "README.md",
        "build_release.py",
        "validate_scale.py",
        "validate_corpus.py",
        "make_wave.py",
        "make_chunks.py",
        "check_batch.py",
        "verify_controls.py",
        "verify_controls_file.py",
        "fix_float_literals.py",
        "fix_case_counts.py",
        "fix_c007.py",
        "gen_batch.py",
        "gen_examples.py",
        "batch_rows_coding.py",
        "batch_rows_eval.py",
        "batch_rows_train1.py",
        "batch_rows_train2.py",
        "run.sh",
    ],
}


read = lambda p: json.loads(p.read_text())
sha = lambda b: hashlib.sha256(b).hexdigest()


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def user_prompt(d):
    if "prompt" in d:
        return d["prompt"]
    if "instruction" in d:
        return d["instruction"]
    return "\n".join(m["content"] for m in d["messages"] if m["role"] == "user")


def model_row(d, status, coding=False):
    """Model-visible view of a draft. Never includes grader-only fields."""
    row = {"id": d["id"], "status": status}
    if "messages" in d:
        row["messages"] = [{k: m[k] for k in ("role", "content")} for m in d["messages"]]
        assert [m["role"] for m in row["messages"]] == ["user", "assistant"]
    else:
        row["prompt"] = d["prompt"]
        if coding:
            # Older accepted batches omit language; the corpus convention is Python.
            row["language"] = d.get("language", "python")
    return row


def draft_shard(rid):
    """Bucket a draft id into a two-character shard directory.

    Hugging Face limits every directory to 10,000 files, so raw/drafts/ is
    sharded by the first two characters of the id.
    """
    return rid[:2]


def build():
    datasets = {name: [] for name in set(SOURCES.values()) | set(TRACKS.values())}
    drafts = {}
    provenance = []

    # 1. Accepted rows from the reviewed per-batch exports.
    for source, name in SOURCES.items():
        for p in sorted((ROOT / "corpus2").glob(f"*/{source}.jsonl")):
            for d in lines(p):
                assert d["id"] not in drafts, d["id"]
                drafts[d["id"]] = d
                datasets[name].append(model_row(d, "accepted", coding=name in CODING))
                provenance.append(
                    {
                        "id": d["id"],
                        "status": "accepted",
                        "dataset": name,
                        "source_file": str(p.relative_to(ROOT)),
                        "source_sha256": sha(p.read_bytes()),
                        "source_id": d.get("source_id"),
                        "source_urls": d.get("source_urls", []),
                    }
                )

    # 2. Unverified rows from the editorial review ledgers.
    verdicts = [
        {**v, "ledger": n, "workflow_run": data.get("workflow_run")}
        for n in LEDGERS
        if (data := read(C / n))
        for v in data["verdicts"]
    ]
    assert Counter(v["editorial"] for v in verdicts) == {"PASS": 1569, "REVISE": 279, "HOLD": 31}
    staged = Counter(v["id"] for v in verdicts)
    queue = {
        p["id"]
        for l in (C / "queue.jsonl").read_text().splitlines()
        for p in json.loads(l)["drafts"]
    }
    pilot = {d["id"] for lane in read(C / "batch-01.json").values() for d in lane}
    assert not queue & pilot and staged == Counter(queue | pilot)
    for v in verdicts:
        p = ROOT / v["path"]
        assert p.resolve().is_relative_to((ROOT / "corpus2" / "draft-waves").resolve())
        assert sha(p.read_bytes()) == v["sha256"]
        d = read(p)
        assert d["id"] == v["id"] and v["acceptance"] == "PENDING"
        if v["editorial"] == "HOLD":
            # Editorial holds stay in the release, flagged so they are never trained on.
            d = read(p)
            assert d["id"] == v["id"]
            drafts[d["id"]] = d
            name = TRACKS[v["track"]]
            datasets[name].append(model_row(d, "hold", coding=name in CODING))
            provenance.append(
                {
                    "id": d["id"],
                    "status": "hold",
                    "dataset": name,
                    "source_file": str(p.relative_to(ROOT)),
                    "source_sha256": v["sha256"],
                    "source_id": d.get("source_id"),
                    "source_urls": d.get("source_urls", []),
                    "review": {k: v.get(k) for k in ("editorial", "ledger", "lane", "model", "findings")},
                }
            )
            continue
        assert d["id"] not in drafts, d["id"]
        drafts[d["id"]] = d
        name = TRACKS[v["track"]]
        datasets[name].append(model_row(d, "unverified", coding=name in CODING))
        provenance.append(
            {
                "id": d["id"],
                "status": "unverified",
                "dataset": name,
                "source_file": str(p.relative_to(ROOT)),
                "source_sha256": v["sha256"],
                "source_id": d.get("source_id"),
                "source_urls": d.get("source_urls", []),
                "review": {
                    k: v.get(k)
                    for k in ("editorial", "ledger", "workflow_run", "lane", "model", "child_run", "receipt_sha256")
                },
            }
        )

    # 3. Scale-up corpus (waves 1-6). Never editorially reviewed; the aggregated
    #    exports and the worker part files together hold every authored row.
    #    Legacy stage-1 rows are re-exported inside coding_tasks.jsonl; they are
    #    tagged from their own audit manifest in step 4, so skip them here.
    legacy_status = {e["id"]: LEGACY_STATUS[e["status"]] for e in read(ROOT / LEGACY_MANIFEST) if e["status"] in LEGACY_STATUS}
    scaleup = {}
    for rel in SCALEUP_FILES:
        for d in lines(ROOT / rel):
            scaleup.setdefault(d["id"], (d, rel))
    for p in sorted((ROOT / "corpus2" / "agents").glob("*.jsonl")):
        for d in lines(p):
            scaleup.setdefault(d["id"], (d, str(p.relative_to(ROOT))))
    for rid, (d, rel) in scaleup.items():
        if rid in drafts or rid in legacy_status:
            continue
        drafts[rid] = d
        name = "design_sft" if "messages" in d else ("design_eval_prompts" if "rubric" in d else "coding_grpo_prompts")
        datasets[name].append(model_row(d, "unreviewed", coding=name in CODING))
        provenance.append(
            {
                "id": rid,
                "status": "unreviewed",
                "dataset": name,
                "source_file": rel,
                "source_sha256": sha((ROOT / rel).read_bytes()),
                "source_id": d.get("source_id"),
                "source_urls": d.get("source_urls", []),
            }
        )

    # 4. Legacy stage-1 corpus. Rows already promoted to accepted exports are
    #    skipped; the rest carry their audit disposition as `held`.
    for rel in LEGACY_FILES:
        for d in lines(ROOT / rel):
            if d["id"] in drafts or d["id"] not in legacy_status:
                continue
            drafts[d["id"]] = d
            name = "design_sft" if "messages" in d else ("design_eval_prompts" if "rubric" in d else "coding_grpo_prompts")
            datasets[name].append(model_row(d, legacy_status[d["id"]], coding=name in CODING))
            provenance.append(
                {
                    "id": d["id"],
                    "status": legacy_status[d["id"]],
                    "dataset": name,
                    "source_file": rel,
                    "source_sha256": sha((ROOT / rel).read_bytes()),
                    "source_id": d.get("source_id"),
                    "source_urls": d.get("source_urls", []),
                }
            )

    # 5. Drafts withheld in per-batch pending/ folders. The same draft can sit in
    #    more than one batch; the first occurrence wins. Defensive drafts go to
    #    the defensive dataset, identified by their id or source_id.
    for p in sorted(ROOT.glob(PENDING_GLOB)):
        for d in lines(p):
            if d["id"] in drafts:
                continue
            drafts[d["id"]] = d
            tag = f"{d['id']} {d.get('source_id', '')}".lower()
            if "messages" in d:
                name = "design_sft"
            elif "rubric" in d:
                name = "design_eval_prompts"
            elif "defense" in tag:
                name = "defensive_grpo_prompts"
            else:
                name = "coding_grpo_prompts"
            datasets[name].append(model_row(d, "pending", coding=name in CODING))
            provenance.append(
                {
                    "id": d["id"],
                    "status": "pending",
                    "dataset": name,
                    "source_file": str(p.relative_to(ROOT)),
                    "source_sha256": sha(p.read_bytes()),
                    "source_id": d.get("source_id"),
                    "source_urls": d.get("source_urls", []),
                }
            )

    # 6. Synthetic coding SFT package (data/sft). Three per-language files merged
    #    into one dataset. Never reviewed: the package's own audit found the rows
    #    collapse to a few templates and the code is unverified, so every row is
    #    `unverified` and must not be treated as reviewed training data.
    datasets["synthetic_coding_sft"] = []
    if SFT_DIR.exists():
        for name in SFT_FILES:
            p = SFT_DIR / name
            for d in lines(p):
                if d["id"] in drafts:
                    continue
                drafts[d["id"]] = d
                datasets["synthetic_coding_sft"].append(
                    {
                        "id": d["id"],
                        "status": "unverified",
                        "language": d["language"],
                        "task_type": d["task_type"],
                        "instruction": d["instruction"],
                        "response": d["response"],
                    }
                )
                provenance.append(
                    {
                        "id": d["id"],
                        "status": "unverified",
                        "dataset": "synthetic_coding_sft",
                        "source_file": str(p.relative_to(ROOT.parents[1])),
                        "source_sha256": sha(p.read_bytes()),
                        "source_id": d.get("source_id"),
                        "source_urls": [],
                    }
                )

    assert Counter(p["id"] for p in provenance) == Counter(drafts.keys())
    assert all(isinstance(user_prompt(d), str) and user_prompt(d).strip() for d in drafts.values())

    expected_files = {}
    for name, rs in datasets.items():
        text = "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in sorted(rs, key=lambda r: r["id"])
        )
        assert not CREDENTIALS.search(text), name
        expected_files[f"data/{name}.jsonl"] = text.encode()
    for rid, d in sorted(drafts.items()):
        # ensure_ascii keeps intentional lone-surrogate test inputs (e.g. "\ud800")
        # as escapes instead of failing UTF-8 encoding.
        text = json.dumps(d, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
        assert not CREDENTIALS.search(text), rid
        # Shard by id prefix: HF limits each directory to 10,000 files.
        expected_files[f"raw/drafts/{draft_shard(rid)}/{rid}.json"] = text.encode()
    for rel in INSTRUCTIONS:
        p = ROOT / rel
        assert p.exists(), rel
        expected_files[f"raw/instructions/{p.name}"] = p.read_bytes()
    # Utility code: the sandbox grader and the corpus tools, so the release can
    # be graded and rebuilt without the private workspace.
    for top, files in CODE_DIRS.items():
        for rel in files:
            p = ROOT / top / rel
            assert p.exists(), f"{top}/{rel}"
            data = p.read_bytes()
            assert not CREDENTIALS.search(data.decode("utf-8", "replace")), f"{top}/{rel}"
            expected_files[f"code/{top}/{rel}"] = data

    provenance_text = "".join(
        json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in sorted(provenance, key=lambda p: p["id"])
    )
    assert not CREDENTIALS.search(provenance_text)
    expected_files["reproduction/source-and-review.jsonl"] = provenance_text.encode()
    expected_files["reproduction/build_release.py"] = Path(__file__).read_bytes()

    counts = {name: dict(Counter(r["status"] for r in rs)) for name, rs in datasets.items()}
    # The manifest hashes every file except itself and the builder copy (self-referential).
    hashed = {n: b for n, b in expected_files.items() if n != "reproduction/build_release.py"}
    manifest = {
        "release_kind": "private_staging_only",
        "rows": {name: len(datasets[name]) for name in sorted(datasets)},
        "by_status": {name: counts[name] for name in sorted(counts)},
        "files": {
            n: {"sha256": sha(b), **({"rows": len(b.splitlines())} if n.endswith(".jsonl") else {})}
            for n, b in sorted(hashed.items())
        },
    }
    expected_files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    expected_files["README.md"] = render_readme(counts).encode()
    return expected_files


def render_readme(counts):
    order = ("design_sft", "design_eval_prompts", "coding_grpo_prompts", "defensive_grpo_prompts", "synthetic_coding_sft")
    statuses = ("accepted", "unverified", "unreviewed", "held", "hold", "pending")

    def cell(name):
        c = counts[name]
        total = sum(c.get(s, 0) for s in statuses)
        return f"`{name}` | {total:,} | " + " | ".join(f"{c.get(s, 0):,}" for s in statuses)

    head = "| Config | Rows | " + " | ".join(statuses) + " |"
    sep = "|---|---:|" + "---:|" * len(statuses)
    rows = "\n".join("| " + cell(n) + " |" for n in order)
    return f"""---
pretty_name: Halo Post-Training Release
language:
- en
tags:
- post-training
- system-design
- grpo
- coding
configs:
- config_name: design_sft
  data_files:
  - split: train
    path: data/design_sft.jsonl
- config_name: design_eval_prompts
  data_files:
  - split: test
    path: data/design_eval_prompts.jsonl
- config_name: coding_grpo_prompts
  data_files:
  - split: train
    path: data/coding_grpo_prompts.jsonl
- config_name: defensive_grpo_prompts
  data_files:
  - split: train
    path: data/defensive_grpo_prompts.jsonl
- config_name: synthetic_coding_sft
  data_files:
  - split: train
    path: data/synthetic_coding_sft.jsonl
---

# Halo Post-Training Release

Canonical private release of the Halo post-training data for the White Circle Halo competition. It replaces the earlier `halo-posttraining-staging` and `halo-posttraining-staging-editorial-1879` snapshots; do not concatenate this release with those snapshots.

## Datasets

One JSON Lines file per dataset type. Every row carries a `status` field that records how far it has gone through review. Filter on `status` before use.

| Status | Meaning | Safe to train or evaluate on? |
|---|---|---|
| `accepted` | Passed the full review and acceptance gate. | Yes |
| `unverified` | Has an editorial verdict (PASS or REVISE) but has not passed acceptance. | No |
| `unreviewed` | From the scale-up corpus. Authored and machine-validated, but never editorially reviewed. | No |
| `held` | Legacy row whose audit left it pending promotion checks or flagged. | No |
| `hold` | Editorial verdict is HOLD. Excluded from acceptance. | No |
| `pending` | Draft withheld in a batch `pending/` folder: Docker drafts or design drafts with unresolved guarantees. | No |

{head}
{sep}
{rows}

| Config | Split | Intended use |
|---|---|---|
| `design_sft` | train | System-design dialogues. Render `messages` for supervised fine-tuning. |
| `design_eval_prompts` | test | Held-out evaluation prompts. Never include these rows in training. |
| `coding_grpo_prompts` | train | General coding rollout prompts. Score candidates against the local grader by `id`. |
| `defensive_grpo_prompts` | train | Defensive-security rollout prompts. Score candidates against the local grader by `id`. |
| `synthetic_coding_sft` | train | Synthetic coding instruction/response pairs in Python, Rust and TypeScript. Every row is `unverified`: the package audit found heavy template repetition and unverified code. Not reviewed training data. |

## Splits and leakage

`design_eval_prompts` is held out. Do not train on it, and do not fold it into any training split. When creating new splits, group by scenario family and source document rather than randomly splitting near-variants. Keep IDs stable across releases so held-out rows stay held out.

## Using the data

```python
from datasets import load_dataset

sft = load_dataset("json", data_files="data/design_sft.jsonl", split="train")
sft = sft.filter(lambda r: r["status"] == "accepted").select_columns(["messages"])
```

For evaluation, send only the `prompt` to the model, save responses by `id`, and score against the matching rubric in `raw/drafts/<id>.json`. For coding, sample completions for each `prompt`, then score with the local grader using `id` to join.

## Raw corpus

`raw/drafts/` holds one JSON file per row, keyed by `id`, containing the full draft: the prompt or messages plus the grader material (rubric, disqualifying errors, reference solution, test cases, incomplete control and starter repository where present). Use it to rebuild `data/` or to score locally. `raw/instructions/` holds the agent briefs and specs used to author the corpus. It is documentation, not data.

## Code

`code/` holds the utility code needed to grade and rebuild the datasets.

| Path | Use |
|---|---|
| `code/sandbox/` | The sandboxed coding RL environment: `env.py` (reward scoring and GRPO group advantages), `verify_all.py` and `run_rollouts.py` (CLIs), per-language `runners/`, the Rust `support/rust_json.rs` module, and the `images/halo-verifier` Docker image. See `code/sandbox/README.md`. |
| `code/tools/` | Corpus validators, wave planners, repair tools and `build_release.py`, which rebuilds this folder from the source workspace. See `code/tools/README.md`. |

The sandbox runs untrusted candidate code with rlimits and, on macOS, a Seatbelt no-network profile. For production rollouts, wrap it in a container or VM.

## Provenance

`manifest.json` records the SHA-256 and row count of every file. `reproduction/source-and-review.jsonl` records, per row, the dataset, status, source path, source hash, citations where supplied, and structured review metadata. It does not include raw agent conversations or reasoning. `reproduction/build_release.py` rebuilds this folder from the local workspace; run it from `runs/vibe-datasets` with `--check` to compare an existing folder byte for byte.

## Status

Only `accepted` rows have passed the acceptance gate. Every other status is kept in the release for completeness and reproduction, not for training or evaluation. These are pilot datasets, not model-performance results.
"""


def main():
    expected = build()
    if "--check" in sys.argv:
        actual = {str(p.relative_to(DEST)) for p in DEST.rglob("*") if p.is_file()}
        assert actual == set(expected), (
            f"missing={sorted(set(expected) - actual)[:5]} extra={sorted(actual - set(expected))[:5]}"
        )
        for name, data in expected.items():
            assert (DEST / name).read_bytes() == data, name
        print("PASS: release folder matches the workspace byte for byte")
        return
    if DEST.exists():
        for p in sorted(DEST.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            else:
                p.rmdir()
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in expected.items():
        p = DEST / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    print(f"PASS: wrote {len(expected)} files to {DEST}")
    print(json.dumps(json.loads(expected["manifest.json"])["by_status"], indent=2))


if __name__ == "__main__":
    main()