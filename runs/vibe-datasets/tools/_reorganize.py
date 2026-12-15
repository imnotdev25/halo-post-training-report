#!/usr/bin/env python3
"""One-shot reorganisation of runs/vibe-datasets into a release-shaped layout.

Every move is recorded in REORG_LOG.json so it can be reversed. Run from
anywhere; paths are resolved from this file's location.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "REORG_LOG.json"

# Scripts -> tools/
SCRIPTS = [
    "batch_rows_coding.py",
    "batch_rows_eval.py",
    "batch_rows_train1.py",
    "batch_rows_train2.py",
    "check_batch.py",
    "fix_c007.py",
    "fix_case_counts.py",
    "fix_float_literals.py",
    "gen_batch.py",
    "gen_examples.py",
    "make_chunks.py",
    "make_wave.py",
    "validate_corpus.py",
    "validate_scale.py",
    "verify_controls.py",
    "verify_controls_file.py",
    "run.sh",
]
# Source / reading material -> sources/
SOURCES = ["raw", "expanded", "out", "expansion", "maps"]
# Authoring scratch -> archive/
ARCHIVE = ["batch.aU7kQv2m", "batch.J8fqGg6o", "batch.mxksRJDV", "plan-t012.md"]
# Caches and temp files -> deleted (regenerable)
DELETE = ["__pycache__", ".ruff_cache", "_inspect_exports.py"]
# Authoring briefs stay at the root: they are the entry-point docs.
KEEP = [
    "README.md",
    "BRIEF.md",
    "EVIDENCE.md",
    "SOURCE_ROLES.md",
    "VIBE_PROCESS.md",
    "corpus",
    "corpus2",
    "sandbox",
]


def mv(src: Path, dst: Path, log: list):
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    shutil.move(str(src), str(dst))
    log.append({"from": str(src.relative_to(ROOT)), "to": str(dst.relative_to(ROOT))})


def main():
    log = []
    for name in SCRIPTS:
        mv(ROOT / name, ROOT / "tools" / name, log)
    for name in SOURCES:
        mv(ROOT / name, ROOT / "sources" / name, log)
    for name in ARCHIVE:
        mv(ROOT / name, ROOT / "archive" / name, log)
    for name in DELETE:
        p = ROOT / name
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        log.append({"from": name, "to": None, "deleted": True})
    # nested caches
    for p in ROOT.rglob("__pycache__"):
        if p.is_dir():
            shutil.rmtree(p)
            log.append({"from": str(p.relative_to(ROOT)), "to": None, "deleted": True})
    LOG.write_text(json.dumps(log, indent=2) + "\n")
    print(f"moved/deleted {len(log)} entries; log at {LOG}")
    print("root now:", sorted(p.name for p in ROOT.iterdir()))


if __name__ == "__main__":
    main()
