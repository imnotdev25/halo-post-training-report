"""Score single read-only PostgreSQL queries against disposable fixtures."""

import contextlib
import getpass
import json
import re
import subprocess
import time

NAME = re.compile(r"[a-z_][a-z_0-9]*", re.I)
TYPES = {"text", "integer", "int", "bigint", "smallint", "boolean", "date", "timestamp", "timestamptz", "numeric"}
TABLE_ALIASES = {
    "next15-coding-c-10": {"bounds": "series_bounds"},
    "next16-coding-a-09": {"rows": "input"},
    "next17-coding-b-09": {"scores": "weekly_scores", "reset": "reset_revision"},
    "next18-coding-b-09": {"rows": "archive_ledger"},
}


def columns_for(prompt, table):
    if table == "input":
        return [[f"c{i}", "text"] for i in range(4)]
    for match in re.finditer(rf"\b{re.escape(table)}\s*\(", prompt, re.I):
        fragment = prompt[match.end():]
        depth, end = 1, 0
        for end, char in enumerate(fragment):
            depth += (char == "(") - (char == ")")
            if depth == 0:
                break
        columns = []
        for column in re.split(r",\s*(?=[a-z_]+\s+)", fragment[:end], flags=re.I):
            parts = column.strip().split()
            if len(parts) >= 2 and NAME.fullmatch(parts[0]) and parts[1].lower() in TYPES:
                columns.append([parts[0], parts[1].lower()])
        if not depth and columns:
            return columns
    raise ValueError(f"Unsupported schema for {table}")


def postgres_contract(task):
    aliases = TABLE_ALIASES.get(task["id"], {})
    keys = task["cases"][0]["input"].keys()
    tables = {key: [aliases.get(key, key), columns_for(task["prompt"], aliases.get(key, key))] for key in keys}
    expected = [case["expected"] for case in task["cases"]]
    wrapped_rows = all(isinstance(row, dict) for row in expected)
    objects = not wrapped_rows and any(isinstance(row, dict) for result in expected for row in result)
    types = {}
    if not (wrapped_rows or objects):
        for result in expected:
            for row in result:
                for index, value in enumerate(row):
                    if value is not None:
                        types.setdefault(index, set()).add(type(value))
    return {"tables": tables, "object_rows": objects, "wrapped_rows": wrapped_rows,
            "text_columns": [index for index, seen in types.items() if seen == {str}]}


def sql_value(value, kind):
    if value is None:
        return "NULL"
    text = json.dumps(value) if isinstance(value, bool) else str(value)
    return f"convert_from(decode('{text.encode().hex()}', 'hex'), 'UTF8')::{kind}"


def table_fixture(key, table, columns, case):
    if (not NAME.fullmatch(table) or not columns
            or any(not NAME.fullmatch(name) or kind not in TYPES for name, kind in columns)):
        raise ValueError("Invalid PostgreSQL fixture schema")
    schema = ", ".join(f'"{name}" {kind}' for name, kind in columns)
    sql = [f'DROP TABLE IF EXISTS "{table}";', f'CREATE TABLE "{table}" ({schema});']
    data = case[key] if isinstance(case[key], list) else [[case[key]]]
    for row in data:
        if isinstance(row, dict):
            row = [row[name] for name, _ in columns]
        values = ", ".join(sql_value(value, kind) for value, (_, kind) in zip(row, columns, strict=True))
        sql.append(f'INSERT INTO "{table}" VALUES ({values});')
    sql.append(f'GRANT SELECT ON "{table}" TO fixture_reader;')
    return "\n".join(sql)


def score_postgres(payload, cwd, env, execute):
    query = payload["source"].strip().removesuffix(";")
    if not re.match(r"(?is)^(SELECT|WITH)\b", query) or ";" in query or "\\" in query:
        raise ValueError("Expected one read-only SELECT statement")
    contract = payload["contract"]
    data = cwd / "pgdata"
    settings = dict(env, PGHOST=str(cwd), PGDATABASE="postgres", PGUSER=getpass.getuser(), PGPORT="12345")
    execute(["initdb", "--no-instructions", "--locale=C", "--encoding=UTF8", "--auth=trust", "-D", str(data)],
            cwd, settings, build=True)
    with subprocess.Popen(["postgres", "-D", str(data), "-h", "", "-k", str(cwd), "-p", "12345",
                           "-c", "fsync=off"], cwd=cwd, env=settings, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as server:
        try:
            for _ in range(50):
                if subprocess.run(["pg_isready", "-q"], env=settings, timeout=2).returncode == 0:
                    break
                if server.poll() is not None:
                    raise ValueError("PostgreSQL stopped during startup")
                time.sleep(0.1)
            else:
                raise ValueError("PostgreSQL startup timed out")
            command = ["psql", "-X", "-qAt", "-v", "ON_ERROR_STOP=1"]
            execute(command, cwd, settings, data=b"CREATE ROLE fixture_reader LOGIN;")
            reader = dict(settings, PGUSER="fixture_reader")
            results, errors = [], []
            for case in payload["inputs"]:
                fixture = "\n".join(table_fixture(key, table, columns, case)
                                    for key, (table, columns) in contract["tables"].items())
                execute(command, cwd, settings, data=fixture.encode())
                script = ('BEGIN READ ONLY; SET LOCAL statement_timeout=5000; '
                          'SET LOCAL TimeZone=\'America/New_York\'; '
                          f'SELECT row_to_json(result)::text FROM ({query}\n) result; ROLLBACK;')
                try:
                    output = execute(command, cwd, reader, data=script.encode()).splitlines()
                except (ValueError, subprocess.TimeoutExpired):
                    errors.append(len(results))
                    results.append(None)
                    continue
                records = [json.loads(line) for line in output]
                if contract["wrapped_rows"]:
                    results.append({"rows": records})
                elif contract["object_rows"]:
                    results.append(records)
                else:
                    text = contract["text_columns"]
                    results.append([[str(value) if index in text and value is not None else value
                                     for index, value in enumerate(record.values())] for record in records])
            return {"results": results, "errors": errors}
        finally:
            with contextlib.suppress(ProcessLookupError):
                server.terminate()
