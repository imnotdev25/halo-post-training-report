"""Interpret scaled teacher-collection acceptance checks at staging and training."""

import json
from contextlib import contextmanager
from datetime import datetime, timezone

REQUIRED_TOOLS = {"context7_search", "web_search"}


def acceptance_issues(record):
    issues = []
    accepted = record.get("accepted", 0)
    minimum = record["minimum_accepted"]
    if accepted < minimum:
        issues.append(f"{accepted} accepted demonstrations, need {minimum}")
    tracks = record.get("accepted_by_track", {})
    missing_tracks = sorted(track for track in record["candidate_tracks"] if not tracks.get(track))
    if missing_tracks:
        issues.append("no accepted examples for " + ", ".join(missing_tracks))
    minimum_docs = record["minimum_documentation"]
    if minimum_docs:
        docs = tracks.get("documentation", 0)
        if docs < minimum_docs:
            issues.append(f"{docs} accepted documentation examples, need {minimum_docs}")
        calls = record.get("accepted_tool_calls", {})
        missing_tools = sorted(tool for tool in REQUIRED_TOOLS if not calls.get(tool))
        if missing_tools:
            issues.append("no accepted call to " + ", ".join(missing_tools))
    return issues


def require_ready(record, run_id):
    if not record.get("native_tools"):
        if record["accepted"] == 0:
            raise ValueError(f"{run_id} has no accepted teacher demonstrations")
        return
    issues = acceptance_issues(record)
    status = record.get("status", "unknown")
    if status == "ready" and not issues:
        return
    progress = f"{record.get('processed', 0)}/{record['tasks']} tasks processed"
    reason = ". ".join([*issues, *record.get("retry_capacity_issues", [])])
    message = f"{run_id} is {status} ({progress})."
    if reason:
        message += f" {reason}."
    raise ValueError(message + f" See halo:/datasets/sft/{run_id}/protocol.json")


@contextmanager
def record_stage(folder, stage, commit):
    status = folder / f"{stage}-status.json"

    def save(state, **fields):
        temporary = status.with_suffix(".partial")
        temporary.write_text(json.dumps(dict(status=state, updated_at=datetime.now(timezone.utc).isoformat(),
                                             **fields), indent=2))
        temporary.replace(status)
        commit()

    save("running")
    try:
        yield
    except BaseException as exc:
        save("failed", error_type=type(exc).__name__)
        raise
    else:
        save("finished")
