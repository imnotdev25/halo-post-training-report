"""Coordinate Harbor and a loopback vLLM endpoint inside one Hugging Face Job."""

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from eval_server import (
    LOCAL_GATEWAY_URL, MAX_MODEL_LEN, MAX_NUM_SEQS, check_command_output, engine_command,
    running_gateway, stop_engine, wait_for_engine,
)
from hf_eval_weights import cached_base, download_base, prepare_base, resolve_adapter
from run import SANDBOX_BACKEND, SANDBOX_STORAGE_MIB, preflight_benchmarks, run_benchmarks

HERE = Path(__file__).resolve().parent
HALO_MOUNT = Path("/volumes/halo")


def harbor_preflight(config, folder, suite):
    from harbor.environments.daytona.environment import _HAS_DAYTONA

    if not _HAS_DAYTONA:
        raise RuntimeError("Harbor could not import its Daytona extra")
    subprocess.run([sys.executable, str(HERE / "patch_harbor_terminus_json.py")], check=True)
    cli = (str(Path(sys.executable).with_name("harbor")),)
    capacity = preflight_benchmarks(config["stage"], concurrency=config["concurrency"], suite_file=suite,
                                   folder=folder, harbor_cli=cli)
    return cli, capacity


def evaluate(config, folder, suite, harbor_cli, capacity):
    stage_start = time.monotonic()
    release = resolve_adapter(config)
    release["snapshot"] = str(cached_base() if config["has_cache"] else download_base())
    staging_seconds = round(time.monotonic() - stage_start, 2)
    # The Hub token is used for staging. Harbor needs only its Daytona and loopback credentials.
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    os.environ["NO_PROXY"] = ",".join(filter(None, (os.environ.get("NO_PROXY"), "127.0.0.1", "localhost")))
    seqs = min(capacity["concurrency"], MAX_NUM_SEQS)
    start = time.monotonic()
    engine = subprocess.Popen(engine_command(release, seqs), env={
        key: value for key, value in {**os.environ, "HF_HUB_OFFLINE": "1"}.items() if key != "DAYTONA_API_KEY"
    })
    try:
        wait_for_engine(engine)
        check_command_output(release["model"])
        key = secrets.token_urlsafe(32)
        with running_gateway(release, key, "127.0.0.1"):
            serving = dict(
                provider="huggingface-jobs", job_id=os.environ.get("HF_JOB_ID"),
                flavor=config["flavor"], vllm=config["vllm"], load_format="runai_streamer",
                repo_id=release["repo_id"], max_model_len=MAX_MODEL_LEN, max_num_seqs=seqs,
                command_format="terminus_json_schema", startup_seconds=round(time.monotonic() - start, 2),
                staging_seconds=staging_seconds, cached_base=config["has_cache"],
                adapter_sha256=(release["adapter"] or {}).get("files_sha256"),
            )
            run_benchmarks(config["stage"], release["checkpoint"], release["model"], LOCAL_GATEWAY_URL,
                           api_key=key, timeout=config["timeout_minutes"] * 60, serving=serving,
                           folder=folder, concurrency=config["concurrency"], suite_file=suite,
                           harbor_cli=harbor_cli, local_gateway=True, preflight_capacity=capacity)
    finally:
        stop_engine(engine)


def main():
    config = json.loads((HERE / "job.json").read_text())
    if not HALO_MOUNT.is_dir():
        raise RuntimeError("Mount the Hugging Face halo artifacts bucket")
    folder = HALO_MOUNT / "evaluations" / config["run_id"]
    folder.mkdir(parents=True, exist_ok=False)
    status_path = folder / "status.json"
    state = dict(provider="huggingface-jobs", job_id=os.environ.get("HF_JOB_ID"), stage=config["stage"],
                 mode="prepare-model" if config["prepare_model"] else
                 "preflight" if config["preflight_only"] else "evaluate",
                 sandbox_backend=SANDBOX_BACKEND, sandbox_storage_mib=SANDBOX_STORAGE_MIB,
                 concurrency=config["concurrency"], status="running")
    status_path.write_text(json.dumps(state, indent=2))
    try:
        if config["prepare_model"]:
            snapshot = prepare_base(config["run_id"])
            state["snapshot"] = str(snapshot)
        else:
            suite = folder / "suite.json"
            shutil.copyfile(HERE / "suite.json", suite)
            harbor_cli, capacity = harbor_preflight(config, folder, suite)
            state.update(requested_concurrency=config["concurrency"], concurrency=capacity["concurrency"])
            if config["preflight_only"]:
                state["checkpoint"] = resolve_adapter(config)["checkpoint"]
                if config["has_cache"]:
                    state["snapshot"] = str(cached_base())
            else:
                evaluate(config, folder, suite, harbor_cli, capacity)
                state["concurrency"] = json.loads((folder / "daytona-capacity.json").read_text())["concurrency"]
    except BaseException as exc:
        state.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                     error=type(exc).__name__)
        raise
    else:
        state["status"] = "finished"
        print(f"Artifacts saved to {folder}", flush=True)
    finally:
        status_path.write_text(json.dumps(state, indent=2))


def handle_termination(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, handle_termination)
    main()
