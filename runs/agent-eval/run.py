"""Run the same pinned public coding smoke at each student checkpoint."""

import argparse
import json
import os
import shlex
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from daytona_capacity import TRIAL_RESERVATION, capacity_plan, check_capacity
from eval_server import LOCAL_GATEWAY_URL, MAX_MODEL_LEN, TERMINUS_EFFORT, TERMINUS_TEMPERATURE

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "smoke.json"
DEFAULT_CONCURRENCY = 16
MAX_TURNS = 100
HARBOR = "harbor[daytona]==0.28.0"
HARBOR_UVX = ("uvx", "--exclude-newer-package", "harbor=2026-12-04T00:00:00Z", "--from", HARBOR, "harbor")
SANDBOX_BACKEND = "daytona"
SANDBOX_ENVIRONMENT = "daytona_environment:QuotaCheckedDaytonaEnvironment"
SANDBOX_STORAGE_MIB = TRIAL_RESERVATION["disk"] * 1024
RESPONSE_RESERVE_TOKENS = 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("base", "sft", "distill", "grpo"))
    parser.add_argument("--checkpoint", required=True, help="Immutable student model or adapter commit")
    parser.add_argument("--model", required=True, help="Student model ID served by the evaluation endpoint")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible student endpoint")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help="Maximum parallel Harbor trials")
    parser.add_argument("--suite-file", type=Path, default=CONFIG_PATH, help="Pinned benchmark suite JSON")
    parser.add_argument("--plan", action="store_true", help="Print the command without using the endpoint")
    args = parser.parse_args()
    try:
        run_benchmarks(args.stage, args.checkpoint, args.model, args.base_url, plan=args.plan,
                       concurrency=args.concurrency, suite_file=args.suite_file)
    except ValueError as exc:
        parser.error(str(exc))


def result_folder(stage):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return HERE / "results" / f"{stage}-{stamp}"


def harbor_command(model, base_url, folder, *, concurrency=DEFAULT_CONCURRENCY, suite_file=CONFIG_PATH,
                   harbor_cli=HARBOR_UVX):
    if concurrency < 1:
        raise ValueError("Use a positive trial concurrency")
    model_info = {"max_input_tokens": MAX_MODEL_LEN - RESPONSE_RESERVE_TOKENS,
                  "litellm_provider": "openai", "mode": "chat"}
    return [
        *harbor_cli, "run", "-c", str(suite_file),
        "--env", SANDBOX_ENVIRONMENT, "--delete", "--override-storage-mb", str(SANDBOX_STORAGE_MIB),
        # Snapshot-backed sandboxes inherit the snapshot's disk size.
        "--ek", "auto_snapshot=false", "--ek", "snapshot_template_name=null", "--ek", "dind_snapshot=null",
        "--agent", "terminus-2", "--model", f"openai/{model}",
        "--api-format", "openai_chat_completions", "--base-url", base_url,
        "--api-key-name", "HALO_EVAL_API_KEY", "--effort", TERMINUS_EFFORT,
        "--agent-kwarg", f"max_turns={MAX_TURNS}", "--agent-kwarg", f"temperature={TERMINUS_TEMPERATURE}",
        "--agent-kwarg", f"model_info={json.dumps(model_info, separators=(',', ':'))}",
        "--n-concurrent", str(concurrency), "--jobs-dir", str(folder), "--job-name", "coding-smoke",
    ]


def run_harbor(command, api_key, log_path, timeout):
    print(f"Harbor output is saved to {log_path}", flush=True)
    daytona_key = os.environ.get("DAYTONA_API_KEY")
    python_path = os.pathsep.join(filter(None, (str(HERE), os.environ.get("PYTHONPATH"))))

    def redact(line):
        line = line.replace(api_key, "[evaluation key]")
        return line.replace(daytona_key, "[Daytona key]") if daytona_key else line

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log, subprocess.Popen(
            command, env=dict(os.environ, HALO_EVAL_API_KEY=api_key, PYTHONUNBUFFERED="1", PYTHONPATH=python_path),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        ) as job:
            def write_output():
                with job.stdout as output:
                    for line in output:
                        redacted = redact(line)
                        log.write(redacted)
                        print(redacted, end="", flush=True)

            with ThreadPoolExecutor(max_workers=1) as pool:
                output = pool.submit(write_output)
                try:
                    status = job.wait(timeout=timeout)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    job.terminate()
                    try:
                        job.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        job.kill()
                    raise
                finally:
                    output.result()
            if status:
                raise subprocess.CalledProcessError(status, command)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            tail = redact("".join(deque(log, maxlen=35)))
        raise RuntimeError(f"Harbor failed. See {log_path}\n{tail}") from exc


def snapshot_suite(folder, suite_file):
    snapshot = folder / "suite.json"
    if not snapshot.exists():
        snapshot.write_bytes(suite_file.read_bytes())
    return snapshot


def preflight_benchmarks(stage, *, concurrency=DEFAULT_CONCURRENCY, suite_file=CONFIG_PATH,
                         folder=None, harbor_cli=HARBOR_UVX):
    if folder is None:
        folder = result_folder(stage)
        folder.mkdir(parents=True, exist_ok=False)
    capacity = check_capacity(concurrency, folder)
    command = harbor_command("halo-preflight", "https://evaluation.invalid/v1", folder,
                             concurrency=capacity["concurrency"], suite_file=snapshot_suite(folder, suite_file),
                             harbor_cli=harbor_cli)
    run_harbor([*command, "--dry-run"], "halo-dry-run-key", folder / "preflight.log", timeout=120)
    return capacity


def run_benchmarks(stage, checkpoint, model, base_url, *, plan=False, api_key=None, timeout=None,
                   serving=None, folder=None, concurrency=DEFAULT_CONCURRENCY, suite_file=CONFIG_PATH,
                   harbor_cli=HARBOR_UVX, local_gateway=False, preflight_capacity=None, resume=None):
    endpoint = urlsplit(base_url)
    valid_https = (endpoint.scheme == "https" and endpoint.hostname and not endpoint.username
                   and not endpoint.password and not endpoint.query and not endpoint.fragment)
    if not valid_https and not (local_gateway and base_url == LOCAL_GATEWAY_URL):
        raise ValueError("Use an HTTPS student endpoint without credentials in the URL")
    folder = folder or result_folder(stage)
    if plan:
        planned = capacity_plan(concurrency, [])["concurrency"]
        print(shlex.join(harbor_command(model, base_url, folder, concurrency=planned, suite_file=suite_file,
                                        harbor_cli=harbor_cli)), flush=True)
        return
    api_key = api_key or os.environ.get("HALO_EVAL_API_KEY")
    if not api_key:
        raise ValueError("Set HALO_EVAL_API_KEY for the student endpoint")
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_suite(folder, suite_file)
    capacity = check_capacity(concurrency, folder, previous=preflight_capacity)
    concurrency = capacity["concurrency"]
    if resume is None:
        command = harbor_command(model, base_url, folder, concurrency=concurrency, suite_file=snapshot,
                                 harbor_cli=harbor_cli)
    else:
        from resume_eval import resume_command

        command = resume_command(folder, base_url, concurrency, harbor_cli)
    print(shlex.join(command), flush=True)
    protocol = dict(stage=stage, checkpoint=checkpoint, model=model, harbor=HARBOR,
                    command=command, suites=json.loads(snapshot.read_text()), serving=serving,
                    concurrency=concurrency, max_turns=MAX_TURNS, sandbox_backend=SANDBOX_BACKEND,
                    sandbox_storage_mib=SANDBOX_STORAGE_MIB, daytona_capacity=capacity)
    if resume is not None:
        protocol["resume_from"] = resume["source_run"]
        if "source_attempt" in resume:
            protocol["source_attempt"] = resume["source_attempt"]
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2))
    run_harbor(command, api_key, folder / "harbor.log", timeout=timeout)
    return folder


if __name__ == "__main__":
    main()
