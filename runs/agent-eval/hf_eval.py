"""Submit the Halo coding evaluations to Hugging Face Jobs."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from eval_checkpoint import validate_selection
from run import CONFIG_PATH, DEFAULT_CONCURRENCY, HARBOR

HERE = Path(__file__).resolve().parent
BUNDLE_PATH = "/opt/halo-eval"
ARTIFACTS_PATH = "/volumes/halo"
CACHE_PATH = "/volumes/huggingface-cache"
VLLM_VERSION = "0.17.0"
GPU_IMAGE = f"vllm/vllm-openai:v{VLLM_VERSION}"
CPU_IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm"
HUB_PACKAGE = "huggingface_hub==1.23.0"
REPO_ID = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)


def selection():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("base", "sft", "distill", "grpo"), default="base")
    parser.add_argument("--checkpoint-run", default="")
    parser.add_argument("--adapter-repo", default="")
    parser.add_argument("--adapter-revision", default="")
    parser.add_argument("--bucket", default="talaviyabhavik/halo", help="Private Hub bucket for evaluation results")
    parser.add_argument("--cache-bucket", default="", help="Private Hub bucket holding pinned model weights")
    parser.add_argument("--flavor", default="rtx-pro-6000")
    parser.add_argument("--namespace", default="")
    parser.add_argument("--suite-file", type=Path, default=CONFIG_PATH)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--timeout-minutes", type=int, default=30)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true", help="Validate Harbor configuration on a CPU Job")
    mode.add_argument("--prepare-model", action="store_true", help="Populate the optional model cache on a CPU Job")
    parser.add_argument("--plan", action="store_true", help="Print the job command without contacting Hugging Face")
    args = parser.parse_args()
    try:
        validate_selection(args.stage, args.checkpoint_run)
        if args.stage == "base":
            if args.adapter_repo or args.adapter_revision:
                raise ValueError("Base evaluations use the pinned GPT-OSS-20B model")
        elif not REPO_ID.fullmatch(args.adapter_repo) or not re.fullmatch(r"[0-9a-f]{40}", args.adapter_revision):
            raise ValueError("Pass the private --adapter-repo and its full 40-character --adapter-revision")
        if args.prepare_model and (not args.cache_bucket or args.stage != "base"):
            raise ValueError("Prepare the pinned base weights with --stage base and --cache-bucket")
        if not REPO_ID.fullmatch(args.bucket) or (args.cache_bucket and not REPO_ID.fullmatch(args.cache_bucket)):
            raise ValueError("Use namespace/bucket-name for Hub buckets")
        if not 1 <= args.timeout_minutes <= 720 or args.concurrency < 1:
            raise ValueError("Use 1–720 evaluation minutes and a positive trial concurrency")
        if not isinstance(json.loads(args.suite_file.read_bytes()), dict):
            raise ValueError("Expected a Harbor suite JSON object")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return args


def job_command(args, bundle):
    cpu = args.preflight_only or args.prepare_model
    packages = (HUB_PACKAGE,) if args.prepare_model else (HARBOR, HUB_PACKAGE)
    bootstrap = (
        'uv venv --python "$(command -v python3)" /tmp/halo-eval-venv && '
        f'uv pip install --python /tmp/halo-eval-venv/bin/python {shlex.join(packages)} && '
        f'exec /tmp/halo-eval-venv/bin/python -u {BUNDLE_PATH}/hf_eval_worker.py'
    )
    command = ["hf", "jobs", "run", "--detach", "--flavor", "cpu-basic" if cpu else args.flavor,
               "--timeout", "90m" if args.prepare_model else f"{args.timeout_minutes + 60}m",
               "--secrets", "HF_TOKEN", "--volume", f"{bundle}:{BUNDLE_PATH}:ro",
               "--volume", f"hf://buckets/{args.bucket}:{ARTIFACTS_PATH}:rw",
               "--env", "HF_HOME=/tmp/huggingface-cache", "--env", "HF_XET_HIGH_PERFORMANCE=1",
               "--env", "LITELLM_LOCAL_MODEL_COST_MAP=True"]
    if not args.prepare_model:
        command += ["--secrets", "DAYTONA_API_KEY"]
    if args.cache_bucket:
        command += ["--volume", f"hf://buckets/{args.cache_bucket}:{CACHE_PATH}:{'rw' if args.prepare_model else 'ro'}"]
    if args.namespace:
        command += ["--namespace", args.namespace]
    return [*command, CPU_IMAGE if cpu else GPU_IMAGE, "--", "bash", "-ec", bootstrap]


def write_bundle(args, folder, run_id):
    for name in ("daytona_capacity.py", "daytona_environment.py",
                 "eval_checkpoint.py", "eval_server.py", "hf_eval_worker.py", "hf_eval_weights.py",
                 "patch_harbor_terminus_json.py", "run.py"):
        shutil.copyfile(HERE / name, folder / name)
    shutil.copyfile(HERE.parent / "grpo/sft_adapter.py", folder / "sft_adapter.py")
    shutil.copyfile(args.suite_file, folder / "suite.json")
    config = dict(run_id=run_id, stage=args.stage, checkpoint_run=args.checkpoint_run, adapter_repo=args.adapter_repo,
                  adapter_revision=args.adapter_revision, concurrency=args.concurrency,
                  timeout_minutes=args.timeout_minutes, has_cache=bool(args.cache_bucket),
                  preflight_only=args.preflight_only, prepare_model=args.prepare_model,
                  flavor=args.flavor, vllm=VLLM_VERSION)
    (folder / "job.json").write_text(json.dumps(config, indent=2))


def main():
    args = selection()
    stage = "cache" if args.prepare_model else args.stage
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"hf-{stage}-{stamp}"
    print(f"Evaluation artifacts: hf://buckets/{args.bucket}/evaluations/{run_id}", flush=True)
    if args.plan:
        print(shlex.join(job_command(args, "<generated-runner-bundle>")), flush=True)
        return
    if not args.prepare_model and not os.environ.get("DAYTONA_API_KEY"):
        raise SystemExit("Set DAYTONA_API_KEY in the launcher environment to submit the HF Job")
    for bucket in dict.fromkeys(filter(None, (args.bucket, args.cache_bucket))):
        info = subprocess.check_output(["hf", "buckets", "info", bucket, "--json"], text=True)
        if json.loads(info).get("private") is not True:
            raise SystemExit(f"Use a private Hugging Face bucket for {bucket}")
    with tempfile.TemporaryDirectory(prefix="halo-hf-eval-") as temporary:
        folder = Path(temporary)
        write_bundle(args, folder, run_id)
        subprocess.run(job_command(args, folder), check=True)


if __name__ == "__main__":
    main()
