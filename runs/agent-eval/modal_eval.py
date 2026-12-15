"""Run coding benchmarks on Modal and persist artifacts on the halo volume."""

import json
import re
import secrets
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import modal

HERE = Path(__file__).resolve().parent
GRPO = HERE.parent / "grpo"
ROOT = Path("/volumes/halo")
CACHE = "/volumes/huggingface-cache"
GPU = "RTX-PRO-6000"
VLLM_VERSION = "0.17.0"
MAX_EVAL_MINUTES = 1080
GPU_STARTUP_TIMEOUT = 900
EVAL_DIR = "evaluations"
app = modal.App("halo-gpt-oss-eval")
halo = modal.Volume.from_name("halo", create_if_missing=True)
cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
volumes = {str(ROOT): halo, CACHE: cache}
cpu_image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.23.0")
             .add_local_file(HERE.parent / "model_cache.py", "/root/model_cache.py", copy=True)
             .add_local_file(HERE / "eval_checkpoint.py", "/root/eval_checkpoint.py", copy=True)
             .add_local_file(GRPO / "sft_adapter.py", "/root/sft_adapter.py", copy=True))
gpu_image = (modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
             .entrypoint([]).uv_pip_install(f"vllm[runai]=={VLLM_VERSION}")
             .add_local_file(HERE / "eval_server.py", "/root/eval_server.py", copy=True)
             .add_local_file(GRPO / "sft_adapter.py", "/root/sft_adapter.py", copy=True))
harbor_image = (modal.Image.debian_slim(python_version="3.12")
                .uv_pip_install("harbor[daytona]==0.28.0")
                .run_commands(
                    """python -c 'from harbor.environments.daytona.environment import _HAS_DAYTONA; assert _HAS_DAYTONA'"""
                )
                .add_local_file(HERE / "run.py", "/root/run.py", copy=True)
                .add_local_file(HERE / "resume_eval.py", "/root/resume_eval.py", copy=True)
                .add_local_file(HERE / "compare_results.py", "/root/compare_results.py", copy=True)
                .add_local_file(HERE / "daytona_capacity.py", "/root/daytona_capacity.py", copy=True)
                .add_local_file(HERE / "daytona_environment.py", "/root/daytona_environment.py", copy=True)
                .add_local_file(HERE / "eval_server.py", "/root/eval_server.py", copy=True)
                .add_local_file(HERE / "patch_harbor_terminus_json.py", "/root/patch_harbor_terminus_json.py", copy=True)
                .run_commands("python /root/patch_harbor_terminus_json.py"))
docs_image = (cpu_image.uv_pip_install("httpx==0.28.1")
              .add_local_file(GRPO / "teacher_tools.py", "/root/teacher_tools.py", copy=True))


@app.function(image=cpu_image, volumes=volumes, timeout=3600,
              secrets=[modal.Secret.from_name("halo-secret", required_keys=["HF_TOKEN"])],
              env={"HF_HOME": CACHE, "HF_XET_HIGH_PERFORMANCE": "1"})
def stage_checkpoint(stage, checkpoint_run):
    from eval_checkpoint import MODEL, REVISION, resolve_checkpoint
    from model_cache import stage_model

    release = resolve_checkpoint(ROOT, CACHE, stage, checkpoint_run)
    return {**release, **stage_model(cache, CACHE, MODEL, REVISION)}


@app.function(image=gpu_image, gpu=GPU, volumes=volumes,
              timeout=MAX_EVAL_MINUTES * 60 + GPU_STARTUP_TIMEOUT + 60,
              min_containers=0, max_containers=1, scaledown_window=2,
              env={"HF_HOME": CACHE, "HF_HUB_OFFLINE": "1"})
def serve_checkpoint(release, token, ready, max_num_seqs, documentation_tools=False):
    start = time.monotonic()
    engine = None
    started = False
    try:
        from eval_server import (
            TUNNEL_PORT, ModelOutputFormatError, check_command_output, engine_command, running_gateway,
            stop_engine, wait_for_engine,
        )

        engine = subprocess.Popen(engine_command(release, max_num_seqs, documentation_tools))
        wait_for_engine(engine)
        command_probe = "skipped"
        if not documentation_tools:
            try:
                check_command_output(release["model"])
                command_probe = "passed"
            except ModelOutputFormatError as exc:
                if release["stage"] != "grpo":
                    raise
                print(f"GRPO command probe failed: {exc}. Checking the engine with its base alias.", flush=True)
                check_command_output("halo-base-weights")
                command_probe = "model_format_error"
        with running_gateway(release, token, "0.0.0.0"), modal.forward(TUNNEL_PORT) as tunnel:
            ready.put({"base_url": tunnel.url.rstrip("/") + "/v1",
                       "startup_seconds": round(time.monotonic() - start, 2), "command_probe": command_probe})
            started = True
            engine.wait()
            raise RuntimeError(f"Inference engine stopped during evaluation with exit code {engine.returncode}")
    except Exception as exc:
        if not started:
            ready.put({"error": str(exc)})
        raise
    finally:
        if engine is not None:
            stop_engine(engine)


def evaluate_on_volume(stage, checkpoint_run, timeout_minutes, concurrency, folder, suite, resume=None):
    from eval_server import MAX_MODEL_LEN, MAX_NUM_SEQS
    from run import preflight_benchmarks, run_benchmarks

    harbor_cli = ("harbor",)
    capacity = preflight_benchmarks(stage, concurrency=concurrency, suite_file=suite, folder=folder,
                                   harbor_cli=harbor_cli)
    release = stage_checkpoint.remote(stage, checkpoint_run)
    if resume is not None and resume["checkpoint"] != release["checkpoint"]:
        raise ValueError("The retry checkpoint differs from the original evaluated commit")
    print(f"Staged {release['model']} at {release['checkpoint']}", flush=True)
    max_num_seqs = min(capacity["concurrency"], MAX_NUM_SEQS)
    token = secrets.token_urlsafe(32)
    with modal.Queue.ephemeral() as ready:
        server = serve_checkpoint.spawn(release, token, ready, max_num_seqs)
        try:
            status = ready.get(timeout=GPU_STARTUP_TIMEOUT)
            if "error" in status:
                raise RuntimeError(status["error"])
            serving = {"gpu": GPU, "vllm": VLLM_VERSION, "load_format": "runai_streamer", "repo_id": release["repo_id"],
                       "max_model_len": MAX_MODEL_LEN, "max_num_seqs": max_num_seqs,
                       "command_format": "terminus_json_schema",
                       "command_probe": status["command_probe"], "malformed_harmony": "agent_parse_failure",
                       "startup_seconds": status["startup_seconds"], "cpu_staging_seconds": release["seconds"]}
            run_benchmarks(stage, release["checkpoint"], release["model"], status["base_url"],
                           api_key=token, timeout=timeout_minutes * 60, serving=serving, folder=folder,
                           concurrency=concurrency, suite_file=suite, harbor_cli=harbor_cli,
                           preflight_capacity=capacity, resume=resume)
        finally:
            server.cancel(terminate_containers=True)
            print("Requested immediate termination of the evaluation GPU.", flush=True)
    return serving


@app.function(image=docs_image, volumes={str(ROOT): halo}, timeout=1800,
              secrets=[modal.Secret.from_name("halo-secret", required_keys=["CONTEXT7_API_KEY", "TAVILY_API_KEY"])])
def check_documentation_tools(run_id, stage, checkpoint_run, prompt):
    from teacher_tools import TOOLS, chat

    release = stage_checkpoint.remote(stage, checkpoint_run)
    token = secrets.token_urlsafe(32)
    with modal.Queue.ephemeral() as ready:
        server = serve_checkpoint.spawn(release, token, ready, 1, True)
        try:
            status = ready.get(timeout=GPU_STARTUP_TIMEOUT)
            if "error" in status:
                raise RuntimeError(status["error"])
            result = chat(status["base_url"] + "/chat/completions", token, release["model"], prompt,
                          tools=TOOLS, max_tokens=4096)
        finally:
            server.cancel(terminate_containers=True)
    result.pop("messages")  # Keep tool timings and the answer, without storing third-party snippets.
    result.update(checkpoint=release["checkpoint"], model=release["model"])
    folder = ROOT / EVAL_DIR / run_id
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "documentation.json").write_text(json.dumps(result, indent=2))
    halo.commit()
    return result


def wait_for_evaluation(run_id, timeout_seconds):
    path = f"/{EVAL_DIR}/{run_id}/status.json"
    deadline = time.monotonic() + timeout_seconds
    next_update = 0
    while time.monotonic() < deadline:
        try:
            status = json.loads(b"".join(halo.read_file(path)))["status"]
        except FileNotFoundError:
            status = "starting"
        if status in {"finished", "failed"}:
            return status
        if time.monotonic() >= next_update:
            print(f"Waiting for evaluation {run_id} ({status}) before requesting Daytona capacity.", flush=True)
            next_update = time.monotonic() + 300
        time.sleep(30)
    raise TimeoutError(f"Preceding evaluation {run_id} did not finish")


@app.function(image=harbor_image, cpu=2, memory=8192, volumes={str(ROOT): halo},
              timeout=24 * 3600,
              secrets=[modal.Secret.from_name("halo-secret", required_keys=["DAYTONA_API_KEY"])],
              env={"LITELLM_LOCAL_MODEL_COST_MAP": "True"})
def run_eval(run_id, stage, checkpoint_run, timeout_minutes, concurrency, suite_bytes, resume_from="", after_eval=""):
    from resume_eval import JOB_NAME, latest_resume_source, prepare_resume, save_interrupted_attempt
    from run import SANDBOX_BACKEND, SANDBOX_STORAGE_MIB

    folder = ROOT / EVAL_DIR / run_id
    suite = folder / "suite.json"
    status = folder / "status.json"
    previous = json.loads(status.read_text()) if status.is_file() else {}
    if previous.get("status") == "finished":
        return {"volume": "halo", "path": f"/{EVAL_DIR}/{run_id}"}
    if previous.get("status") == "failed":
        raise ValueError("Use --resume-from to retry a failed evaluation")
    folder.mkdir(parents=True, exist_ok=True)
    run_status = dict(stage=stage, concurrency=concurrency, sandbox_backend=SANDBOX_BACKEND,
                      sandbox_storage_mib=SANDBOX_STORAGE_MIB)
    if after_eval:
        run_status["after_eval"] = after_eval
    current_result = folder / JOB_NAME / "result.json"
    result = json.loads(current_result.read_text()) if current_result.is_file() else None
    completed = bool(result and result["finished_at"] and not result["stats"]["n_pending_trials"])
    if previous.get("status") == "running" and not completed:
        attempt = save_interrupted_attempt(folder)
        print(f"Preserved the interrupted evaluation in {attempt}", flush=True)
    if "after_eval_status" in previous:
        run_status["after_eval_status"] = previous["after_eval_status"]
    if "resume_from" in previous:
        run_status["resume_from"] = previous["resume_from"]
    waiting = bool(after_eval and "after_eval_status" not in run_status)
    status.write_text(json.dumps({**run_status, "status": "waiting" if waiting else "running"}))
    halo.commit()
    serving = {}
    try:
        if waiting:
            # Reserve time for this run's own Harbor timeout and startup.
            wait_seconds = 24 * 3600 - timeout_minutes * 60 - GPU_STARTUP_TIMEOUT - 4200
            run_status["after_eval_status"] = wait_for_evaluation(after_eval, wait_seconds)
            halo.reload()
            status.write_text(json.dumps({**run_status, "status": "running"}))
            halo.commit()
        if not completed:
            source = latest_resume_source(folder)
            if source is None and resume_from:
                source = folder.with_name(resume_from)
            resume = None
            if source is not None:
                suite_bytes = (source / "suite.json").read_bytes()
                resume = prepare_resume(source, folder, stage)
                run_status["resume_from"] = str(source.relative_to(folder.parent))
            suite.write_bytes(suite_bytes)
            status.write_text(json.dumps({**run_status, "status": "running"}))
            halo.commit()
            serving = evaluate_on_volume(stage, checkpoint_run, timeout_minutes, concurrency, folder, suite, resume=resume)
            result = json.loads(current_result.read_text())
        if not result["finished_at"] or result["stats"]["n_pending_trials"]:
            raise RuntimeError("Harbor exited before finishing all planned trials")
    except Exception as exc:
        status.write_text(json.dumps({**run_status, "status": "failed", "error": type(exc).__name__}))
        raise
    else:
        capacity = json.loads((folder / "daytona-capacity.json").read_text())
        if stage == "distill" and after_eval.startswith("grpo-"):
            from compare_results import compare_runs

            try:
                comparison = compare_runs(folder, folder.with_name(after_eval))
            except (OSError, KeyError, ValueError) as exc:
                comparison = {"error": str(exc)}
            (folder / "comparison.json").write_text(json.dumps(comparison, indent=2))
        status.write_text(json.dumps({**run_status, "requested_concurrency": concurrency,
                                      "concurrency": capacity["concurrency"], "status": "finished"}))
        return {"volume": "halo", "path": f"/{EVAL_DIR}/{run_id}", **serving}
    finally:
        halo.commit()


def download_eval_results(local_folder):
    from modal.types import FileEntryType

    remote = PurePosixPath(EVAL_DIR, local_folder.name)
    entries = [entry for entry in halo.iterdir(f"/{remote}") if entry.type == FileEntryType.FILE]
    if not entries:
        raise FileNotFoundError(f"No files saved to halo:/{remote}")

    def copy(entry):
        target = local_folder / PurePosixPath(entry.path.lstrip("/")).relative_to(remote)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as output:
            for chunk in halo.read_file(entry.path):
                output.write(chunk)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(copy, entries))


@app.local_entrypoint()
def main(stage: str = "base", checkpoint_run: str = "", timeout_minutes: int = 30,
         concurrency: int = 16, suite_file: str = "", background: bool = False, documentation_prompt: str = "",
         resume_from: str = "", after_eval: str = ""):
    from eval_checkpoint import validate_selection
    from run import CONFIG_PATH, SANDBOX_BACKEND, result_folder

    validate_selection(stage, checkpoint_run)
    if after_eval and not re.fullmatch(r"(?:base|sft|distill|grpo)-\d{8}T\d{12}Z", after_eval):
        raise ValueError("Use a saved evaluation ID for --after-eval")
    if resume_from and (suite_file or not re.fullmatch(rf"{stage}-\d{{8}}T\d{{12}}Z", resume_from)):
        raise ValueError("Use --resume-from with the saved evaluation ID for this stage and its original suite")
    if documentation_prompt:
        if background or suite_file or resume_from or after_eval:
            raise ValueError("Run the documentation smoke separately from Harbor benchmarks")
        folder = result_folder(f"{stage}-docs")
        result = check_documentation_tools.remote(folder.name, stage, checkpoint_run, documentation_prompt)
        print(json.dumps(result, indent=2), flush=True)
        print(f"Saved halo:/{EVAL_DIR}/{folder.name}/documentation.json", flush=True)
        return
    if not 1 <= timeout_minutes <= MAX_EVAL_MINUTES:
        raise ValueError(f"Use a benchmark timeout of 1 to {MAX_EVAL_MINUTES} minutes")
    if concurrency < 1:
        raise ValueError("Use a positive trial concurrency")
    suite = Path(suite_file).expanduser().resolve() if suite_file else CONFIG_PATH
    suite_bytes = suite.read_bytes()
    json.loads(suite_bytes)
    local_folder = result_folder(stage)
    remote_path = f"halo:/{EVAL_DIR}/{local_folder.name}"
    call = run_eval.spawn(local_folder.name, stage, checkpoint_run, timeout_minutes, concurrency, suite_bytes,
                          resume_from, after_eval)
    print(f"Evaluation {local_folder.name} submitted as {call.object_id} on {SANDBOX_BACKEND}. "
          f"Results go to {remote_path}.", flush=True)
    if background:
        print(f"Follow Harbor logs with: modal app logs {app.app_id} --function-call {call.object_id} -f", flush=True)
        return
    try:
        result = call.get()
        print(json.dumps(result, indent=2), flush=True)
    finally:
        try:
            download_eval_results(local_folder)
            print(f"Downloaded evaluation results to {local_folder}.", flush=True)
        except Exception as exc:
            print(f"Local download was incomplete ({type(exc).__name__}). Check {remote_path}.", flush=True)
