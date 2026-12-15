"""Recover passing demonstrations from a committed collection checkpoint."""

import hashlib
import json


def recover(folder, tasks, protocol):
    source = json.loads((folder / "protocol.json").read_text())
    for key in ("native_tools", "base_model", "base_revision", "tasks_sha256", "grader_image"):
        if source.get(key) != protocol[key]:
            raise ValueError(f"Retry source differs in {key}. Use the same task pack, base model and grader.")
    payload = (folder / "train.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != source["training_sha256"]:
        raise ValueError("Retry source training file differs from its saved hash")
    training = [json.loads(line) for line in payload.splitlines()]
    audit = [json.loads(line) for line in (folder / "teacher-audit.jsonl").read_bytes().splitlines()]
    if len(training) != source["accepted"] or len(audit) != source["processed"]:
        raise ValueError("Retry source files do not match their saved row counts")

    indices = {task["id"]: index for index, task in enumerate(tasks)}
    recovered = {}
    previous = -1
    training_index = 0
    for item in audit:
        index = indices.get(item["id"], -1)
        if index <= previous or item["track"] != tasks[index]["track"]:
            raise ValueError("Retry source audit does not match task-pack order and tracks")
        previous = index
        options = []
        if item["status"] == "passed":
            winners = [attempt for attempt in item["attempts"] if attempt.get("selected")]
            if len(winners) != 1 or winners[0]["execution_reward"] != 1.0 or training_index >= len(training):
                raise ValueError(f"Retry source lacks a unique passing answer for {item['id']}")
            options = [(training[training_index], winners[0])]
            training_index += 1
        recovered[index] = (options, item)
    if training_index != len(training):
        raise ValueError("Retry source training rows do not match the accepted audit rows")
    return recovered
