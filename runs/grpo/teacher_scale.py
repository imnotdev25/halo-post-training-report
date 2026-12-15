"""Collect and retain per-task distillation evidence before GPU training."""

import ast
import asyncio
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import httpx

from distillation_checks import REQUIRED_TOOLS, acceptance_issues
from rewards import candidate_source
from teacher_tools import DOCS, SYSTEM, TOOLS, WEB

BATCH_TASKS = 16
CHECKPOINT_TASKS = 4
HEARTBEAT_SECONDS = 30


def write_checkpoint(folder, training, audit, protocol):
    for name, data in (
        ("train.jsonl", "".join(json.dumps(row) + "\n" for row in training)),
        ("teacher-audit.jsonl", "".join(json.dumps(row) + "\n" for row in audit)),
    ):
        path = folder / name
        temporary = path.with_suffix(".partial")
        temporary.write_text(data)
        temporary.replace(path)
        if name == "train.jsonl":
            protocol["training_sha256"] = hashlib.sha256(data.encode()).hexdigest()
    path = folder / "protocol.json"
    path.with_suffix(".partial").write_text(json.dumps(protocol, indent=2))
    path.with_suffix(".partial").replace(path)
    if protocol.get("status") in {"failed", "preflight_failed", "insufficient_demonstrations"}:
        keys = ("status", "phase", "error_type", "acceptance_issues", "retry_capacity_issues",
                "processed", "accepted", "outcomes", "updated_at")
        failure = {key: protocol[key] for key in keys if key in protocol}
        partial = folder / "failure.partial"
        partial.write_text(json.dumps(failure, indent=2))
        partial.replace(folder / "failure.json")


def extract_code(answer, repo):
    if not isinstance(answer, str) or "<|" in answer:
        return None
    if not repo:
        return candidate_source(answer)
    code = answer.strip()
    if code.startswith(("```python\n", "```py\n", "```\n")) and code.endswith("\n```"):
        code = code.split("\n", 1)[1][:-4]
    if not code or len(code) > 65536:
        return None
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return code


async def control_failure(task, grade, trace=None):
    repo = task.get("repo")
    controls = (
        ("reference", task["reference"], 1.0), ("incomplete", task["incomplete"], 0.5),
        ("noop", "pass" if repo else "def solve(value): pass", 0.0),
    )
    for name, code, expected in controls:
        reward = await grade(extract_code(code, repo), task["cases"], repo)
        if trace is not None:
            trace("grader_control", control=name, expected_reward=expected, execution_reward=reward)
        if reward != expected:
            return {"control": name, "expected_reward": expected, "execution_reward": reward}
    return None


def can_recheck_controls(task, entry):
    return (not task.get("repo") and entry.get("status") == "failed_controls" and entry.get("control") == "incomplete"
            and entry.get("expected_reward") == 0.5 and entry.get("execution_reward") == 0.0
            and "invariant_probe_reward" not in entry)


async def recheck_controls(task, grade, archive, audit, previous):
    archive("grader_control_reused", control="reference", execution_reward=1.0)
    invariants = [case for case in task["cases"] if case["kind"] == "invariant"]
    reward = await grade(extract_code(task["incomplete"], None), invariants, None, invariant_probe=True)
    audit["invariant_probe_reward"] = reward
    archive("grader_invariant_probe", control="incomplete", cases=len(invariants),
            expected_reward=0.5, execution_reward=reward)
    if reward != 0.5:
        return {key: previous[key] for key in ("control", "expected_reward", "execution_reward")}
    noop_reward = await grade("def solve(value): pass", task["cases"], None)
    archive("grader_control", control="noop", expected_reward=0.0, execution_reward=noop_reward)
    if noop_reward != 0.0:
        return {"control": "noop", "expected_reward": 0.0, "execution_reward": noop_reward}
    return None


async def attempt(task, model, sample, ask, grade, emit, archive):
    record = {"teacher": model, "sample": sample}
    phase = "gateway"
    started = time.monotonic()
    emit("teacher_request_started", **record)
    try:
        response = await ask(task, model, partial(archive, teacher=model, sample=sample))
        gateway_seconds = round(time.monotonic() - started, 2)
        record["gateway_seconds"] = gateway_seconds
        record.update(reported_model=response["reported_model"], finish_reason=response["finish_reason"],
                      usage=response["usage"], lookups=response["lookups"])
        messages = [
            {**{key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id") if key in message},
             **({"content": ""} if message.get("tool_calls") else {})}
            for message in response["messages"]
        ]
        archive("teacher_response", **record, messages=messages, answer=response["answer"])
        emit("teacher_response", teacher=model, sample=sample, gateway_seconds=gateway_seconds,
             finish_reason=response["finish_reason"], lookups=response["lookups"])
        code = extract_code(response["answer"], task.get("repo"))
        if response["finish_reason"] != "stop":
            record["status"] = "unfinished"
            return None, record
        need_lookup = task.get("lookup")
        if need_lookup:
            required_tool = WEB if need_lookup["web"] else DOCS
            if not any(event["results"] and event["tool"] == required_tool for event in response["lookups"]):
                record.update(status="missing_documentation", required_tool=required_tool)
                return None, record
        phase = "grading"
        grade_started = time.monotonic()
        emit("candidate_grading_started", teacher=model, sample=sample)
        reward = await grade(code, task["cases"], task.get("repo"))
        record.update(execution_reward=reward, grading_seconds=round(time.monotonic() - grade_started, 2),
                      status="passed" if reward == 1.0 else "failed_grading")
        if reward == 1.0:
            messages = response["messages"] + [{"role": "assistant", "content": code}]
            tools_visible = bool(need_lookup or task.get("source_status") == "pilot")
            if tools_visible:
                messages[0]["content"] = SYSTEM + "\nReturn only a complete Python solution defining solve(value)."
            if need_lookup:
                if need_lookup["web"]:
                    messages[1]["content"] += " Check an official documentation source on the web."
            for message in messages:
                message.pop("reasoning_content", None)
                if message.get("tool_calls"):
                    message["content"] = ""
                for call in message.get("tool_calls", []):
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
            return {"messages": json.dumps(messages), "tools": json.dumps(TOOLS if tools_visible else [])}, record
    except Exception as exc:
        # Exception bodies can contain provider request data.
        record.update(status="attempt_error", phase=phase, error_type=type(exc).__name__)
        if isinstance(exc, httpx.HTTPStatusError):
            record["http_status"] = exc.response.status_code
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            record["error_kind"] = "timeout"
    finally:
        record["elapsed_seconds"] = round(time.monotonic() - started, 2)
        archive("attempt_finished", **record)
        emit("attempt_finished", **{key: value for key, value in record.items() if key != "reported_model"})
    return None, record


async def collect_task(task, models, samples, ask, grade, emit, archive, attempt_slots,
                       previous=None, recheck_negative_controls=False):
    audit = {"id": task["id"], "track": task["track"], "source_status": task["source_status"], "attempts": []}
    emit = partial(emit, task_id=task["id"], track=task["track"])
    archive = partial(archive, task_id=task["id"], track=task["track"])
    started = time.monotonic()
    emit("controls_started", cases=len(task["cases"]))
    try:
        if recheck_negative_controls and previous and can_recheck_controls(task, previous):
            failure = await recheck_controls(task, grade, archive, audit, previous)
        elif recheck_negative_controls and previous and previous["status"] == "no_passing_teacher":
            audit["grader_controls_reused"] = True
            archive("grader_controls_reused", previous_status=previous["status"])
            failure = None
        else:
            failure = await control_failure(task, grade, archive)
    except Exception as exc:
        audit.update(status="grader_error", error_type=type(exc).__name__)
    else:
        if failure:
            audit.update(status="failed_controls", **failure)
    audit["control_seconds"] = round(time.monotonic() - started, 2)
    emit("controls_finished", **{key: value for key, value in audit.items()
                                 if key not in {"id", "track", "source_status", "attempts"}})
    if "status" in audit:
        return [], audit
    async def evaluate(model, sample):
        async with attempt_slots:
            return await attempt(task, model, sample, ask, grade, emit, archive)

    scored = await asyncio.gather(*(evaluate(model, sample) for model in models for sample in range(samples)))
    audit["attempts"] = [outcome for _, outcome in scored]
    selected = [(row, outcome) for row, outcome in scored if row is not None]
    audit.update(status="passed" if selected else "no_passing_teacher",
                 elapsed_seconds=round(time.monotonic() - started, 2))
    emit("task_finished", status=audit["status"], passing_attempts=len(selected), elapsed_seconds=audit["elapsed_seconds"])
    return selected, audit


def checkpoint_rows(completed, protocol):
    # Recompute in pack order so asynchronous completions don't change final teacher selection.
    training, audit = [], []
    selected, by_track, coverage = Counter(), Counter(), Counter()
    for index in sorted(completed):
        options, entry = completed[index]
        if options:
            row, winner = min(options, key=lambda option: selected[option[1]["teacher"]])
            selected[winner["teacher"]] += 1
            by_track[entry["track"]] += 1
            coverage.update({event["tool"] for event in winner["lookups"] if event["results"]})
            training.append(row)
            entry = {**entry, "attempts": [{**outcome, "selected": True} if outcome is winner else outcome
                                           for outcome in entry["attempts"]]}
        audit.append(entry)
    protocol.update(processed=len(audit), accepted=len(training), accepted_by_track=dict(by_track),
                    accepted_tool_calls=dict(coverage), teacher_selected=dict(selected),
                    outcomes=dict(Counter(entry["status"] for entry in audit)))
    return training, audit


def retry_candidates(tasks, completed, protocol, recheck_negative_controls=False):
    missing_tools = REQUIRED_TOOLS - protocol["accepted_tool_calls"].keys() if protocol["minimum_documentation"] else set()
    docs_only = needs_only_documentation(protocol)
    tools_only = (docs_only and missing_tools
                  and protocol["accepted_by_track"].get("documentation", 0) >= protocol["minimum_documentation"])
    candidates, tool_repairs = [], []
    for index, task in enumerate(tasks):
        options, audit = completed.get(index, ([], {}))
        if docs_only and task["track"] != "documentation":
            continue
        if audit.get("status") == "failed_controls" and not (recheck_negative_controls and can_recheck_controls(task, audit)):
            continue
        lookup = task.get("lookup")
        required_tool = (WEB if lookup["web"] else DOCS) if lookup else None
        if tools_only and required_tool not in missing_tools:
            continue
        if not options:
            candidates.append(index)
        elif required_tool in missing_tools:
            tool_repairs.append(index)
    return candidates + tool_repairs


def retry_batch_size(protocol):
    tracks = protocol["accepted_by_track"]
    missing_tracks = protocol["candidate_tracks"].keys() - tracks.keys()
    missing_tools = REQUIRED_TOOLS - protocol["accepted_tool_calls"].keys() if protocol["minimum_documentation"] else set()
    return min(BATCH_TASKS, max(1, len(missing_tracks), len(missing_tools),
                                protocol["minimum_accepted"] - protocol["accepted"],
                                protocol["minimum_documentation"] - tracks.get("documentation", 0)))


def needs_only_documentation(protocol):
    return (protocol["accepted"] >= protocol["minimum_accepted"]
            and all(protocol["accepted_by_track"].get(track) for track in protocol["candidate_tracks"]
                    if track != "documentation"))


def retry_capacity_issues(tasks, completed, scheduled, protocol):
    new_examples = [index for index in scheduled if not completed.get(index, ([], {}))[0]]
    tracks = Counter(tasks[index]["track"] for index in new_examples)
    docs = protocol["accepted_by_track"].get("documentation", 0) + tracks["documentation"]
    accepted = protocol["accepted"] + len(new_examples)
    issues = []
    if accepted < protocol["minimum_accepted"]:
        issues.append(f"At most {accepted} accepted examples are possible from this retry pool")
    if docs < protocol["minimum_documentation"]:
        issues.append(f"At most {docs} accepted documentation examples are possible from this retry pool")
    return issues


async def collect(folder: Path, tasks, models, samples, minimum, minimum_docs, concurrency, ask, grade, commit,
                  protocol, preflight, recovered=None, *, recheck_negative_controls=False):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "tasks.jsonl").write_text("".join(json.dumps(task) + "\n" for task in tasks))
    completed = dict(recovered or {})
    protocol.update(minimum_accepted=minimum, minimum_documentation=minimum_docs,
                    candidate_tracks=dict(Counter(task["track"] for task in tasks)))
    scheduled = list(range(len(tasks)))
    if recovered is not None:
        checkpoint_rows(completed, protocol)
        scheduled = (retry_candidates(tasks, completed, protocol, recheck_negative_controls)
                     if acceptance_issues(protocol) else [])
        controls_scheduled = sum(index in completed and can_recheck_controls(tasks[index], completed[index][1])
                                 for index in scheduled)
        protocol.update(reused_demonstrations=protocol["accepted"], reused_audit_rows=len(completed),
                        tasks_scheduled=len(scheduled), retried_tasks=0,
                        skipped_failed_controls=protocol["outcomes"].get("failed_controls", 0) - controls_scheduled)
        if capacity := retry_capacity_issues(tasks, completed, scheduled, protocol):
            protocol.update(retry_capacity_issues=capacity, tasks_scheduled=0,
                            skipped_failed_controls=protocol["outcomes"].get("failed_controls", 0))
            scheduled = []
        if recheck_negative_controls:
            protocol.update(recheck_negative_controls=True, negative_controls_scheduled=controls_scheduled if scheduled else 0,
                            negative_controls_rechecked=0)
    pending = set()
    task_slots = asyncio.Semaphore(concurrency)
    attempt_slots = asyncio.Semaphore(concurrency)
    started = time.monotonic()
    with (
        (folder / "teacher-events.jsonl").open("w", encoding="utf-8", buffering=1) as events,
        (folder / "teacher-attempts.jsonl").open("w", encoding="utf-8", buffering=1) as attempts,
    ):
        def emit(event, **fields):
            line = json.dumps(dict(event=event, timestamp=datetime.now(timezone.utc).isoformat(), **fields))
            events.write(line + "\n")
            print(line, flush=True)

        def archive(event, **fields):
            attempts.write(json.dumps(dict(event=event, timestamp=datetime.now(timezone.utc).isoformat(), **fields))
                           + "\n")

        async def save(event, **fields):
            training, audit = checkpoint_rows(completed, protocol)
            protocol["updated_at"] = datetime.now(timezone.utc).isoformat()
            if "pending" in fields:
                protocol["pending_in_batch"] = fields["pending"]
                protocol["batch_end"] = fields["last_task"]
            emit(event, processed=protocol["processed"], accepted=protocol["accepted"],
                 accepted_by_track=protocol["accepted_by_track"], outcomes=protocol["outcomes"],
                 elapsed_seconds=round(time.monotonic() - started, 2), **fields)
            write_checkpoint(folder, training, audit, protocol)
            await commit()

        async def evaluate_task(index):
            async with task_slots:
                _, previous = completed.get(index, ([], {}))
                return await collect_task(tasks[index], models, samples, ask, grade, emit, archive, attempt_slots,
                                          previous, recheck_negative_controls)

        protocol["phase"] = "preflight"
        await save("preflight_started", tasks=len(tasks), tasks_scheduled=len(scheduled),
                   teachers=list(models), samples_per_teacher=samples,
                   concurrency=concurrency, request_timeout_seconds=protocol.get("teacher_timeout_seconds"))
        try:
            if scheduled:
                preflight_task = asyncio.create_task(preflight(emit, [tasks[index] for index in scheduled]))
                pending = {preflight_task}
                while pending:
                    _, pending = await asyncio.wait(pending, timeout=HEARTBEAT_SECONDS)
                    if pending:
                        await save("preflight_heartbeat")
                preflight_task.result()
            protocol["phase"] = "collection"
            await save("preflight_finished")
            start = 0
            while start < len(scheduled):
                batch_size = BATCH_TASKS
                if recovered is not None:
                    if not acceptance_issues(protocol):
                        emit("retry_target_reached", retried_tasks=protocol["retried_tasks"],
                             remaining_candidates=len(scheduled) - start)
                        break
                    eligible = set(retry_candidates(tasks, completed, protocol, recheck_negative_controls))
                    scheduled[start:] = [index for index in scheduled[start:] if index in eligible]
                    if start == len(scheduled):
                        break
                    batch_size = retry_batch_size(protocol)
                stop = min(start + batch_size, len(scheduled))
                emit("batch_started", first_task=start + 1, last_task=stop, tasks_total=len(scheduled))
                indices = {asyncio.create_task(evaluate_task(index)): index for index in scheduled[start:stop]}
                pending = set(indices)
                deadline = time.monotonic() + HEARTBEAT_SECONDS
                unsaved = 0
                while pending:
                    done, pending = await asyncio.wait(pending, timeout=max(0, deadline - time.monotonic()),
                                                       return_when=asyncio.FIRST_COMPLETED)
                    for future in done:
                        index = indices[future]
                        options, entry = future.result()
                        if recheck_negative_controls and "invariant_probe_reward" in entry:
                            protocol["negative_controls_rechecked"] += 1
                        previous = completed.get(index)
                        if options or previous is None or not previous[0]:
                            completed[index] = (options, entry)
                    if recovered is not None:
                        protocol["retried_tasks"] += len(done)
                    unsaved += len(done)
                    if unsaved >= CHECKPOINT_TASKS or not pending or time.monotonic() >= deadline:
                        await save("checkpoint" if unsaved else "heartbeat", first_task=start + 1, last_task=stop,
                                   pending=len(pending))
                        deadline = time.monotonic() + HEARTBEAT_SECONDS
                        unsaved = 0
                start = stop
        except BaseException as exc:
            for future in pending:
                future.cancel()
            state = "preflight_failed" if protocol["phase"] == "preflight" else "failed"
            protocol.update(status=state, error_type=type(exc).__name__)
            try:
                await save("collection_failed", phase=protocol["phase"], error_type=type(exc).__name__)
            finally:
                await asyncio.gather(*pending, return_exceptions=True)
            raise
        issues = acceptance_issues(protocol)
        protocol.update(status="insufficient_demonstrations" if issues else "ready", phase="finished",
                        acceptance_issues=issues)
        await save("collection_finished", status=protocol["status"], acceptance_issues=issues)
    return protocol
