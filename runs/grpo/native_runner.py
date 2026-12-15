"""Build a standalone solution once and run its JSON cases inside Daytona."""

import contextlib
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ASSETS = Path(__file__).resolve().parent
MAX_OUTPUT = 262144
RUST_MAIN = """
fn main() {
    use std::io::Read;
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).expect("read stdin");
    let input = jsonval::parse(&text).expect("invalid JSON input");
    println!("{}", jsonval::to_string(&solve(&input)));
}
"""


def command_output(command, cwd, env, *, data=b"", build=False):
    def limits():
        cpu = 100 if build else 8
        size = (256 << 20) if build else MAX_OUTPUT
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))

    with tempfile.TemporaryFile() as output, subprocess.Popen(
        command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.DEVNULL,
        preexec_fn=limits, start_new_session=True,
    ) as proc:
        try:
            proc.communicate(data, timeout=120 if build else 10)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        if proc.returncode != 0:
            raise ValueError("candidate build or execution failed")
        output.seek(0)
        result = output.read(MAX_OUTPUT + 1)
        if len(result) > MAX_OUTPUT:
            raise ValueError("candidate output exceeded the limit")
        return result


def stage(language, source, workdir, env):
    if language in {"javascript", "typescript"}:
        path = workdir / "solution.js"
        if language == "typescript":
            (workdir / "solution.ts").write_text(source)
            command_output(["tsc", "--strict", "--target", "ES2022", "--module", "commonjs",
                            "--noEmitOnError", "solution.ts"], workdir, env, build=True)
        else:
            path.write_text(source)
        return ["node", str(ASSETS / "run_node_driver.js"), str(path)]
    if language == "sql":
        path = workdir / "solution.sql"
        path.write_text(source)
        return [sys.executable, "-I", str(ASSETS / "run_sql.py"), str(path)]
    if language == "go":
        (workdir / "main.go").write_text(source)
        command_output(["go", "build", "-p", "2", "-o", "app", "main.go"], workdir, env, build=True)
    elif language == "rust":
        support = (ASSETS / "rust_json.rs").read_text()
        (workdir / "main.rs").write_text(f"mod jsonval {{\n{support}\n}}\nuse jsonval::Value;\n{source}\n{RUST_MAIN}")
        command_output(["rustc", "--edition", "2021", "-o", "app", "main.rs"], workdir, env, build=True)
    else:
        raise ValueError(f"Unsupported native language {language}")
    return ["./app"]


def run_cases(payload):
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        env = dict(PATH=os.environ["PATH"], HOME=tmp, TMPDIR=tmp, LANG="C.UTF-8",
                   GOCACHE=str(workdir / "gocache"), GOTOOLCHAIN="local", GOPROXY="off",
                   GOSUMDB="off", CGO_ENABLED="0", GOMAXPROCS="2")
        for name in ("CARGO_HOME", "RUSTUP_HOME"):
            if name in os.environ:
                env[name] = os.environ[name]
        inputs = payload["inputs"]
        if "files" in payload:
            sys.path.insert(0, str(ASSETS))
            from repo_native import prepare_repository

            command, cwd = prepare_repository(payload, workdir, env, command_output, ASSETS)
        elif payload["language"] == "java":
            sys.path.insert(0, str(ASSETS))
            from java_native import stage_java

            command, inputs = stage_java(payload, workdir, env, command_output)
            cwd = workdir
        elif payload["language"] == "postgresql":
            sys.path.insert(0, str(ASSETS))
            from postgres_native import score_postgres

            return score_postgres(payload, workdir, env, command_output)
        else:
            command = stage(payload["language"], payload["source"], workdir, env)
            cwd = workdir
        if payload["language"] != "java":
            return [json.loads(command_output(command, cwd, env, data=json.dumps(value).encode()))
                    for value in inputs]
        results, errors = [], []
        for value in inputs:
            try:
                result = json.loads(command_output(command, cwd, env, data=json.dumps(value).encode()))
            except (ValueError, subprocess.TimeoutExpired):
                errors.append(len(results))
                result = None
            results.append(result)
        return {"results": results, "errors": errors}


if __name__ == "__main__":
    try:
        print(json.dumps(run_cases(json.load(sys.stdin)), allow_nan=False))
    except (ValueError, UnicodeError, subprocess.TimeoutExpired):
        sys.exit(1)
