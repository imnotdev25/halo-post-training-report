"""Grade standalone code in disposable, network-disabled Daytona sandboxes."""

import json
import shlex
from pathlib import Path

from rewards import CODING_LANGUAGES, HARNESS, execution_reward, invariant_probe_reward

IMAGE = "img_BWHPEBaDzCg5BbW3jBL2Br"
REGION = "us-east-ash-1"
COMMAND = f"python3 -I -c {shlex.quote(HARNESS)} < /tmp/halo-input.json && head -c 262145 /tmp/results"
NATIVE_ASSETS = Path(__file__).resolve().parent / "grpo_native"
NATIVE_SUPPORT = {"javascript": "run_node_driver.js", "typescript": "run_node_driver.js",
                  "rust": "rust_json.rs", "sql": "run_sql.py",
                  "java": "java_native.py", "postgresql": "postgres_native.py"}
NATIVE_EXECUTION_SECONDS = 230
NATIVE_DISK_GIB = 10


def score_daytona(code, cases, repo=None, startup_timeout_seconds=90, *, invariant_probe=False, language="python",
                  driver=None, contract=None):
    from daytona import Daytona, DaytonaConfig
    from daytona.v2 import Resources

    if language not in CODING_LANGUAGES:
        raise ValueError(f"Unsupported Daytona grader language {language}")
    repository = repo is not None and driver is not None
    native = language != "python" or repository
    if native and (invariant_probe or (repo is not None and not repository)):
        raise ValueError("Invalid grader mode for native candidate")
    inputs = [case["input"] for case in cases]
    payload = {"source": code, "inputs": inputs}
    if invariant_probe:
        if repo is not None or not cases or any(case["kind"] != "invariant" for case in cases):
            raise ValueError("The probe requires invariant cases for a standalone Python function")
        payload["invariant_probe"] = True
    command = COMMAND
    create_options = {}
    execution_seconds = 25
    if native:
        payload["language"] = language
        if contract is not None:
            payload["contract"] = contract
        command = "python3 -I /tmp/native_runner.py < /tmp/halo-input.json"
        execution_seconds = NATIVE_EXECUTION_SECONDS
        create_options["resources"] = Resources(cpu=1, cpu_max=1, memory=4, memory_max=4,
                                                disk=NATIVE_DISK_GIB, disk_max=NATIVE_DISK_GIB)
    if repository:
        payload = dict(files={**repo["files"], **code}, entry=repo["entry"], driver=driver, language=language,
                       inputs=inputs)
    elif repo is not None:
        from teacher_repo import RUN_REPO, repository_contract

        payload = {"files": {**repo["files"], repo["editable"][0]: code}, "entry": repo["entry"],
                   "function": repository_contract(repo), "inputs": inputs}
        command = f"python3 -I -c {shlex.quote(RUN_REPO)} < /tmp/halo-input.json && head -c 262145 /tmp/results"
    with Daytona(DaytonaConfig(request_timeout=45, max_response_bytes=1048576)) as client:
        sandbox = client.v2.create(
            IMAGE, region=REGION, persistent=False, user="node", network_policy={"block_all": True},
            lifecycle_policy={"timeout_seconds": startup_timeout_seconds + execution_seconds + 65,
                              "on_timeout": "delete"},
            volumes=[], secrets=[], wait_seconds=0, create_timeout_seconds=startup_timeout_seconds,
            **create_options,
        )
        try:
            if sandbox.state != "started":
                sandbox.wait(timeout=startup_timeout_seconds)
            if native:
                sandbox.fs.write_bytes("/tmp/native_runner.py", (NATIVE_ASSETS / "native_runner.py").read_bytes())
                if repository:
                    sandbox.fs.write_bytes("/tmp/repo_native.py", (NATIVE_ASSETS / "repo_native.py").read_bytes())
                if support := NATIVE_SUPPORT.get(language):
                    sandbox.fs.write_bytes(f"/tmp/{support}", (NATIVE_ASSETS / support).read_bytes())
            sandbox.fs.write_bytes("/tmp/halo-input.json", json.dumps(payload).encode())
            response = sandbox.exec(command, execution_timeout=execution_seconds, timeout=execution_seconds + 15)
            if response.exit_code != 0 or len(response.stdout) > 262144:
                return 0.0
            try:
                results = json.loads(response.stdout)
            except (ValueError, TypeError):
                return 0.0
            if language in {"java", "postgresql"}:
                if not isinstance(results, dict) or results.keys() != {"results", "errors"}:
                    return 0.0
                errors = results["errors"]
                if not isinstance(errors, list) or any(type(i) is not int or not 0 <= i < len(cases) for i in errors):
                    return 0.0
                return execution_reward(cases, results["results"], errors=set(errors))
            return (invariant_probe_reward if invariant_probe else execution_reward)(cases, results)
        finally:
            sandbox.delete()
