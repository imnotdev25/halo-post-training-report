"""Corrections to draft controls identified by local native replay."""

import json


OBJECT_PARSER = """
        if (s.charAt(i) == '{') {
            i++;
            Map<String, Object> fields = new HashMap<>();
            skip();
            if (s.charAt(i) == '}') { i++; return fields; }
            do {
                skip();
                String key = str();
                skip();
                if (s.charAt(i++) != ':') throw new IllegalArgumentException();
                fields.put(key, v());
                skip();
            } while (s.charAt(i++) == ',');
            return fields;
        }
"""


def repair_native_controls(task):
    task_id = task["id"]
    if task_id == "next14-coding-c-10":
        return {**task, "incomplete": task["incomplete"].replace("public class Control", "public class Solution")}
    if task_id == "next15-coding-c-01":
        return {**task, **{name: task[name].replace("Object v(){ skip();", f"Object v(){{ skip(); {OBJECT_PARSER}")
                           for name in ("reference", "incomplete")}}
    if task_id == "next16-coding-a-08":
        cases = json.loads(json.dumps(task["cases"]).replace("ink-", "ink"))
        return {**task, "cases": cases}
    if task_id in {"next15-coding-a-09", "next16-coding-a-09"}:
        cases = [dict(case) for case in task["cases"]]
        if task_id == "next15-coding-a-09":
            cases[1]["expected"] = ["SR", "QP"]
        else:
            cases[0]["kind"] = "invariant"
        return {**task, "cases": cases}
    return task
