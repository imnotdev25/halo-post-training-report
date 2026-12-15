"""Launch from the planning workspace with modal run runs/coding-baseline/modal_baseline.py."""

import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
SEEDS = (17, 29, 43)
MAX_TOKENS = 4096
TASKS_PER_BATCH = 96
ENGINE_SETTINGS = dict(gpu_memory_utilization=0.96, max_num_seqs=128,
                       max_num_batched_tokens=16384, enable_chunked_prefill=True)
USER_INSTRUCTION = "Write a complete Python solution, including imports. Return only Python code.\n\n"
app = modal.App("halo-gpt-oss-20b-coding-baseline")
model_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
halo_volume = modal.Volume.from_name("halo", create_if_missing=True)
halo_root = Path("/volumes/halo")
model_mount = "/volumes/huggingface-cache"
judge_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install("evalplus==0.3.1")
    .add_local_file(HERE / "evalplus_worker.py", "/opt/bench/worker.py", copy=True)
    .add_local_file(HERE / "datasets.json", "/opt/bench/datasets.json", copy=True)
    .add_local_file(HERE / "extract.py", "/root/extract.py", copy=True)
)
inference_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm[runai]==0.11.2")
    .run_commands(
        """python -c 'import sys, vllm; assert sys.version_info[:2] == (3, 12); assert vllm.__version__ == "0.11.2"'"""
    )
    .add_local_file(HERE / "extract.py", "/root/extract.py", copy=True)
    .add_local_file(HERE.parent / "gpu_metrics.py", "/root/gpu_metrics.py", copy=True)
)
stage_image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.23.0")
               .add_local_file(HERE.parent / "model_cache.py", "/root/model_cache.py", copy=True))


@app.function(image=stage_image, timeout=3600, volumes={model_mount: model_cache},
              env={"HF_HOME": model_mount, "HF_XET_HIGH_PERFORMANCE": "1"})
def stage_student():
    from model_cache import stage_model

    return stage_model(model_cache, model_mount, MODEL, REVISION)


@app.function(image=judge_image, volumes={str(halo_root): halo_volume}, timeout=3600,
              env={"XDG_CACHE_HOME": str(halo_root / "datasets/cache")})
def get_tasks(suite):
    manifest = halo_root / "datasets/evalplus/0.3.1" / f"{suite}.json"
    subprocess.run(["python", "/opt/bench/worker.py", suite, str(halo_root)], check=True)
    halo_volume.commit()
    return json.loads(manifest.read_text())


def extract_solution(output):
    from extract import extract_code

    return extract_code(output)


@app.cls(image=inference_image, gpu="H200", timeout=1800, max_containers=1,
         scaledown_window=30, retries=0, volumes={model_mount: model_cache, str(halo_root): halo_volume},
         env={"HF_HOME": model_mount, "HF_DATASETS_CACHE": str(halo_root / "datasets/hf"), "HF_HUB_OFFLINE": "1"})
class Generator:
    snapshot: str = modal.parameter()

    @modal.enter()
    def load(self):
        from vllm import LLM

        start = time.monotonic()
        self.model = LLM(model=self.snapshot, load_format="runai_streamer",
                         max_model_len=8192, seed=17, generation_config="vllm", **ENGINE_SETTINGS)
        self.init_seconds = round(time.monotonic() - start, 2)
        print(f"vLLM initialized with Run:ai in {self.init_seconds:.2f}s", flush=True)

    @modal.method()
    def generate(self, tasks, stamp, offset):
        from gpu_metrics import gpu_metrics, monitor_gpu

        folder = halo_root / "runs/coding-baseline" / stamp / "batches"
        folder.mkdir(parents=True, exist_ok=True)
        trace = folder / f"{offset:05d}-gpu.csv"
        with monitor_gpu(trace):
            start = time.monotonic()
            samples = generate_batch(self.model, tasks)
            duration = time.monotonic() - start
        metrics = gpu_metrics(trace.read_text(), duration, sum(s["output_tokens"] for s in samples))
        if not metrics["samples"]:
            raise RuntimeError("nvidia-smi did not record GPU telemetry")
        metrics["engine_init_seconds"] = self.init_seconds
        (folder / f"{offset:05d}-metrics.json").write_text(json.dumps(metrics))
        (folder / f"{offset:05d}.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
        halo_volume.commit()
        print(json.dumps(metrics), flush=True)
        return samples


def generate_batch(model, tasks):
    from vllm import SamplingParams

    tokenizer = model.get_tokenizer()
    inputs = []
    params = []
    requests = []
    for task in tasks:
        messages = [{"role": "user", "content": USER_INSTRUCTION + task["prompt"]}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            reasoning_effort="medium")
        for seed in SEEDS:
            inputs.append({"prompt_token_ids": ids})
            params.append(SamplingParams(n=1, seed=seed, temperature=0.6, top_p=0.95,
                                         max_tokens=MAX_TOKENS, skip_special_tokens=False))
            requests.append((task, seed))
    outputs = model.generate(inputs, params, use_tqdm=False)
    samples = []
    for (task, seed), response in zip(requests, outputs, strict=True):
        choice = response.outputs[0]
        samples.append(dict(index=task["index"], seed=seed, task_id=task["task_id"],
                            dataset=task["dataset"], finish_reason=choice.finish_reason,
                            output_tokens=len(choice.token_ids), solution=extract_solution(choice.text),
                            raw=choice.text))
    return samples


def grade(sample, task):
    fixture = b"".join(halo_volume.read_file(task["fixture"]))
    if hashlib.sha256(fixture).hexdigest() != task["fixture_hash"]:
        raise RuntimeError(f"Corrupt fixture for {task['task_id']}")
    box = modal.Sandbox.create("python", "/opt/bench/worker.py", app=app, image=judge_image,
                               block_network=True, cpu=(1, 1), memory=(4096, 4096), timeout=240)
    try:
        box.filesystem.write_bytes(fixture, "/tmp/fixture.pkl")
        box.stdin.write((json.dumps(sample) + "\n").encode())
        box.stdin.drain()
        box.wait()
        if box.returncode:
            raise RuntimeError(f"Grading sandbox exited {box.returncode} for index {sample['index']}")
        lines = [s for s in box.stdout.read().splitlines() if s.startswith("GRADE ")]
        if len(lines) != 1:
            raise RuntimeError(f"Incomplete grading response for index {sample['index']}")
        return json.loads(lines[0][6:])
    finally:
        box.terminate()


@app.local_entrypoint()
def main(suite: str = "full"):
    if suite not in {"full", "smoke"}:
        raise ValueError("suite must be full or smoke")
    print(f"Baseline launcher {Path(__file__).resolve()}\n"
          f"Modal mounts: halo -> {halo_root}, huggingface-cache -> {model_mount}", flush=True)
    tasks = get_tasks.remote(suite)
    dataset_config = json.loads((HERE / "datasets.json").read_text())
    for dataset in dataset_config["datasets"]:
        name = dataset["id"]
        subset = [t for t in tasks if t["dataset"] == name]
        count = dataset["count"] if suite == "full" else dataset_config["smoke_count_per_dataset"]
        if len({t["task_id"] for t in subset}) != count or len(subset) != count:
            raise RuntimeError(f"Unexpected {name} subset")
        sample = {"index": subset[0]["index"]}
        if not grade(sample, subset[0])["passed"] or grade({**sample, "solution": "pass"}, subset[0])["passed"]:
            raise RuntimeError(f"{name} grader failed its controls")
    staged = stage_student.remote()
    print(json.dumps(staged), flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = HERE / stamp
    out.mkdir()
    (out / "tasks.json").write_text(json.dumps(tasks, indent=2))
    protocol = dict(suite=suite, model=MODEL, revision=REVISION, seeds=SEEDS, gpu="H200",
                    vllm="0.11.2", evalplus="0.3.1", temperature=0.6, top_p=0.95,
                    load_format="runai_streamer", model_staging_seconds=staged["seconds"],
                    reasoning_effort="medium", max_tokens=MAX_TOKENS, instruction=USER_INSTRUCTION,
                    engine=ENGINE_SETTINGS, tasks_per_batch=TASKS_PER_BATCH, datasets=dataset_config)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    with halo_volume.batch_upload() as upload:
        for name in ("tasks.json", "protocol.json"):
            upload.put_file(out / name, f"/runs/coding-baseline/{stamp}/{name}")
    generator = Generator(snapshot=staged["snapshot"])
    samples = []
    for offset in range(0, len(tasks), TASKS_PER_BATCH):
        samples.extend(generator.generate.remote(tasks[offset:offset+TASKS_PER_BATCH], stamp, offset))
    (out / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    expected = {(t["task_id"], seed) for t in tasks for seed in SEEDS}
    if len(samples) != len(expected) or {(s["task_id"], s["seed"]) for s in samples} != expected:
        raise RuntimeError("Incomplete generation")
    with ThreadPoolExecutor(max_workers=4) as pool, (out / "scores.jsonl").open("w") as log:
        scores = []
        for sample, verdict in zip(samples, pool.map(grade, samples, (tasks[s["index"]] for s in samples)), strict=True):
            row = dict(task_id=sample["task_id"], dataset=sample["dataset"], seed=sample["seed"], **verdict)
            log.write(json.dumps(row) + "\n")
            log.flush()
            scores.append(row)
    summary = []
    for dataset in ("humaneval", "mbpp"):
        for seed in SEEDS:
            group = [s for s in scores if s["dataset"] == dataset and s["seed"] == seed]
            passed = sum(s["passed"] for s in group)
            summary.append(dict(dataset=dataset, seed=seed, passed=passed, total=len(group),
                                plus_pass_at_1=passed / len(group)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with halo_volume.batch_upload() as upload:
        for name in ("samples.jsonl", "scores.jsonl", "summary.json"):
            upload.put_file(out / name, f"/runs/coding-baseline/{stamp}/{name}")
    print(json.dumps(summary, indent=2))
    print(out)
