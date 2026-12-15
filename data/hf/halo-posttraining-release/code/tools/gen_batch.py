"""Assemble the first authoring batch and write reply.txt for check_batch.py."""

import json
from pathlib import Path

import batch_rows_train1
import batch_rows_train2
import batch_rows_eval
import batch_rows_coding

BATCH_DIR = Path(__file__).resolve().parent.parent / "archive" / "batch.aU7kQv2m"

NOTES = (
    "All 16 system-design rows were authored from the staged catalogs only. EVIDENCE.md concepts were mapped to "
    "entries in REFERENCES.md, ENGINEERING_BLOGS.md and ROADMAP_RESOURCES.md, and every source URL was checked "
    "against those staged catalogs. No article prose was copied; all companies, tenants and workload figures are "
    "fictional or hypothetical and labeled as assumptions where they carry the argument. The batch covers eight "
    "topics: migrations and reconciliation, multi-tenant authorization, queues and backpressure, caching and "
    "partitioning, session delivery and fan-out, observability and incident response, API compatibility, and "
    "regional failover. Each evaluation row reserves its primary reference (Stripe online migrations, Slack "
    "real-time messaging, Microsoft queue-based load leveling, AWS idempotent APIs) exclusively for evaluation, "
    "and no training row uses those four URLs, so the train/eval provenance split is strict rather than "
    "first-URL-only. Coding drafts use only the four supplied synthetic-python source IDs (0002, 0009, 0010, 0018) "
    "with new fictional scenarios focused on safe input handling, configuration constraints, integrity and data "
    "isolation. Per SOURCE_ROLES.md, AgentTrove material informed message shape only; no FastAPI Tasks, "
    "Terminal-Bench, EvalPlus, LiveCodeBench, BaxBench or UltraTerminal items were used or paraphrased; "
    "harness-adapters was left untouched for its follow-on repository-agent experiment; and Vyber07 contributed "
    "defensive topic vocabulary only. Limitations: the coding reference and incomplete controls were executed "
    "locally against all cases and the reference passes every case while the incomplete passes all functional "
    "cases and fails at least one invariant case, but no scored rollouts have run and no isolated-sandbox "
    "execution has occurred; catalog claims were not re-fetched during authoring; and the training difficulty "
    "mix (one introductory, six intermediate, five advanced) is a calibration choice to revisit once rubric "
    "grading data exists."
)


def main():
    batch = {
        "design_train": batch_rows_train1.ROWS + batch_rows_train2.ROWS,
        "design_eval": batch_rows_eval.ROWS,
        "coding_drafts": batch_rows_coding.ROWS,
        "notes": NOTES,
    }
    BATCH_DIR.mkdir(exist_ok=True)
    (BATCH_DIR / "reply.txt").write_text(json.dumps(batch, ensure_ascii=False, indent=2) + "\n")
    print("Wrote %s" % (BATCH_DIR / "reply.txt"))
    print("train=%d eval=%d coding=%d" % (
        len(batch["design_train"]), len(batch["design_eval"]), len(batch["coding_drafts"])))


if __name__ == "__main__":
    main()