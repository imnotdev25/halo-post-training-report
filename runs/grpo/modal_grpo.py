"""Run a graded coding task pack through Modal and Halo offline GRPO."""
import hashlib
import json
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
NATIVE_VERIFIERS = HERE.parent.parent / "data/hf/halo-posttraining-release/code/sandbox"
MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
ROOT = Path("/volumes/halo")
CACHE = "/volumes/huggingface-cache"
SCORE_RUN_ID = r"(?:coding|design)-\d{8}T\d{12}Z"
TEACHER_TIMEOUT_SECONDS = 300
TEACHER_GRADER_STARTUP_SECONDS = 180
app = modal.App("halo-coding-grpo")
halo = modal.Volume.from_name("halo", create_if_missing=True)
hub = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
halo_secret = modal.Secret.from_name(
    "halo-secret", required_keys=["HF_TOKEN", "WANDB_API_KEY"]
)
gpu_volumes = {str(ROOT): halo, CACHE: hub}
gpu_env = {"HF_HOME": CACHE, "HF_DATASETS_CACHE": str(ROOT / "datasets/hf")}
gpu_image = (modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
             .entrypoint([]).uv_pip_install("vllm[runai]==0.11.2")
             .add_local_file(HERE / "rollouts.py", "/root/rollouts.py", copy=True)
             .add_local_file(HERE / "sft_adapter.py", "/root/sft_adapter.py", copy=True)
             .add_local_file(HERE.parent / "gpu_metrics.py", "/root/gpu_metrics.py", copy=True))
stage_image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.23.0")
               .add_local_file(HERE.parent / "model_cache.py", "/root/model_cache.py", copy=True)
               .add_local_file(HERE / "sft_adapter.py", "/root/sft_adapter.py", copy=True))
trainer_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python="3.12")
                 .entrypoint([]).env({"PYTHONPATH": "/workspace:/root"})
                 .uv_pip_install("huggingface_hub==1.23.0")
                 .add_local_file(HERE / "train.py", "/opt/grpo/train.py", copy=True)
                 .add_local_file(HERE / "peft_warm_start.py", "/opt/grpo/peft_warm_start.py", copy=True)
                 .add_local_file(HERE / "sft_adapter.py", "/root/sft_adapter.py", copy=True)
                 .run_commands(
                     """python -c 'from huggingface_hub import HfApi, CommitOperationAdd'""",
                     '/usr/bin/python3 -c "import torch, halo, transformers, wandb"',
                 )
                 .add_local_file(HERE / "train_runtime.py", "/root/train_runtime.py", copy=True)
                 .add_local_file(HERE / "hub_artifacts.py", "/root/hub_artifacts.py", copy=True))
cpu_image = modal.Image.debian_slim(python_version="3.12")
judge_image = cpu_image.add_local_file(HERE / "rewards.py", "/root/rewards.py", copy=True)
author_image = judge_image.add_local_file(HERE / "sft_author.py", "/root/sft_author.py", copy=True)
grader_image = (cpu_image.pip_install("daytona==2.4.1")
                .add_local_file(HERE / "daytona_grader.py", "/root/daytona_grader.py", copy=True)
                .add_local_file(HERE / "native_runner.py", "/root/grpo_native/native_runner.py", copy=True)
                .add_local_file(HERE / "repo_native.py", "/root/grpo_native/repo_native.py", copy=True)
                .add_local_file(HERE / "java_native.py", "/root/grpo_native/java_native.py", copy=True)
                .add_local_file(HERE / "postgres_native.py", "/root/grpo_native/postgres_native.py", copy=True)
                .add_local_file(NATIVE_VERIFIERS / "runners/run_node_driver.js",
                                "/root/grpo_native/run_node_driver.js", copy=True)
                .add_local_file(NATIVE_VERIFIERS / "runners/run_sql.py", "/root/grpo_native/run_sql.py", copy=True)
                .add_local_file(NATIVE_VERIFIERS / "support/rust_json.rs", "/root/grpo_native/rust_json.rs", copy=True)
                .add_local_file(HERE / "teacher_repo.py", "/root/teacher_repo.py", copy=True)
                .add_local_file(HERE / "rewards.py", "/root/rewards.py", copy=True))
teacher_image = judge_image.add_local_file(HERE / "ergo_teacher.py", "/root/ergo_teacher.py", copy=True)
teacher_scale_image = (judge_image.uv_pip_install("httpx==0.28.1")
                       .add_local_file(HERE / "daytona_grader.py", "/root/daytona_grader.py", copy=True)
                       .add_local_file(HERE / "teacher_repo.py", "/root/teacher_repo.py", copy=True)
                       .add_local_file(HERE / "teacher_retry.py", "/root/teacher_retry.py", copy=True)
                       .add_local_file(HERE / "teacher_scale.py", "/root/teacher_scale.py", copy=True)
                       .add_local_file(HERE.parent / "sft/distillation_checks.py", "/root/distillation_checks.py", copy=True)
                       .add_local_file(HERE / "teacher_tools.py", "/root/teacher_tools.py", copy=True))


@app.function(image=stage_image, volumes=gpu_volumes, timeout=3600,
              env={"HF_HOME": CACHE, "HF_XET_HIGH_PERFORMANCE": "1"})
def stage_student(sft_run=""):
    from model_cache import stage_model
    from sft_adapter import published_sft

    adapter = published_sft(ROOT, sft_run, MODEL, REVISION) if sft_run else None
    return {**stage_model(hub, CACHE, MODEL, REVISION), "sft_adapter": adapter}


@app.cls(image=gpu_image, gpu="H200", timeout=1800, max_containers=1,
         scaledown_window=30, volumes=gpu_volumes, env={**gpu_env, "HF_HUB_OFFLINE": "1"})
class Rollout:
    snapshot: str = modal.parameter()
    max_batched_tokens: int = modal.parameter()
    sft_release: str = modal.parameter(default="")
    max_prompt_tokens: int = modal.parameter(default=1024)

    @modal.enter()
    def load(self):
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        from sft_adapter import fingerprints

        start = time.monotonic()
        self.lora_request = None
        lora_options = {}
        if self.sft_release:
            release = json.loads(self.sft_release)
            if fingerprints(Path(release["path"])) != release["files_sha256"]:
                raise ValueError("The rollout adapter differs from the verified SFT release")
            self.lora_request = LoRARequest(release["run_id"], 1, release["path"])
            lora_options = {"enable_lora": True, "max_lora_rank": 8}
        self.engine = LLM(model=self.snapshot, load_format="runai_streamer",
                          max_model_len=max(4096, self.max_prompt_tokens + 2052), gpu_memory_utilization=0.96,
                          max_num_seqs=128,
                          max_num_batched_tokens=self.max_batched_tokens,
                          enable_chunked_prefill=True, generation_config="vllm", **lora_options)
        self.init_seconds = round(time.monotonic() - start, 2)
        print(f"vLLM initialized with Run:ai in {self.init_seconds:.2f}s", flush=True)

    @modal.method()
    def generate(self, run_id, offset, prompts, samples):
        from gpu_metrics import gpu_metrics, monitor_gpu
        from rollouts import generate_batch

        path = ROOT / "datasets/grpo" / run_id / "rollouts" / f"{offset:06d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        trace = path.with_name(f"{offset:06d}-gpu.csv")
        with monitor_gpu(trace):
            start = time.monotonic()
            rows = list(generate_batch(self.engine, prompts, samples, lora_request=self.lora_request,
                                       max_prompt_tokens=self.max_prompt_tokens))
            duration = time.monotonic() - start
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        metrics = gpu_metrics(trace.read_text(), duration, sum(row["output_tokens"] for row in rows))
        metrics.update(load_format="runai_streamer", engine_init_seconds=self.init_seconds)
        path.with_name(f"{offset:06d}-metrics.json").write_text(json.dumps(metrics))
        print(json.dumps(metrics), flush=True)
        halo.commit()
        return rows


@app.function(image=judge_image, secrets=[halo_secret], timeout=900)
def judge(model, entries):
    from rewards import judge_request

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda pair: judge_request(model, *pair), entries))


@app.function(image=author_image, secrets=[halo_secret], timeout=120, max_containers=4)
def author(model, source):
    from sft_author import draft_task

    try:
        return {"task": draft_task(model, source)}
    except ValueError as exc:
        return {"rejection": str(exc)}


@app.function(image=grader_image, secrets=[modal.Secret.from_name("halo-secret", required_keys=["DAYTONA_API_KEY"])],
              timeout=420, max_containers=5)
def score_candidate(code, cases, repo=None, startup_timeout_seconds=90, *, invariant_probe=False, language="python",
                    driver=None, contract=None):
    from daytona import DaytonaError

    from daytona_grader import score_daytona

    try:
        return score_daytona(code, cases, repo, startup_timeout_seconds, invariant_probe=invariant_probe,
                             language=language, driver=driver, contract=contract)
    except DaytonaError as exc:
        raise RuntimeError(f"Daytona {language} grader failed: {exc}") from None


def score(code, cases, language="python", contract=None):
    return 0.0 if code is None else score_candidate.remote(code, cases, language=language, contract=contract)


def score_repo(code, task):
    if code is None:
        return 0.0
    return score_candidate.remote(code, task["cases"], task["repo"], language=task["language"], driver=task["driver"])


@app.function(image=teacher_image, timeout=150, max_containers=4,
              secrets=[modal.Secret.from_name("halo-secret")])
def ask_teacher(prompt):
    from ergo_teacher import ask_ergo

    return ask_ergo(prompt)


@app.function(image=teacher_image, timeout=150, max_containers=4,
              secrets=[modal.Secret.from_name("halo-secret", required_keys=["JUDGE_API_KEY", "JUDGE_BASE_URL"])])
def ask_gateway(prompt, model):
    from ergo_teacher import ask_gateway_teacher

    return ask_gateway_teacher(prompt, model)


@app.function(image=teacher_scale_image, timeout=24 * 3600, max_containers=1, volumes={str(ROOT): halo},
              secrets=[modal.Secret.from_name("halo-secret", required_keys=["JUDGE_API_KEY", "JUDGE_BASE_URL"])])
async def collect_teachers(run_id, tasks, models, samples, minimum, minimum_docs, concurrency, task_pack,
                           request_timeout, retry_run="", recheck_negative_controls=False):
    import os

    import httpx

    from daytona_grader import IMAGE
    from teacher_repo import render_prompt
    from teacher_retry import recover
    from teacher_scale import collect, control_failure, write_checkpoint
    from teacher_tools import DOCS, SYSTEM, TOOLS, WEB, chat_async, run_tool

    endpoint = os.environ["JUDGE_BASE_URL"].rstrip("/") + "/chat/completions"
    tool_cache = {}

    async def preflight(emit, scheduled):
        if any(task.get("lookup") for task in scheduled):
            for required in ("CONTEXT7_API_KEY", "TAVILY_API_KEY"):
                if not os.environ.get(required):
                    raise ValueError(f"Set {required} in halo-secret to collect documentation demonstrations")
            for name, args in ((DOCS, {"query": "datetime date isocalendar", "library": "Python"}),
                               (WEB, {"query": "Python documentation datetime date isocalendar"})):
                emit("preflight_check_started", check=name)
                result = await run_tool(client, name, args, tool_cache)
                emit("preflight_check_finished", check=name, results=len(result["results"]),
                     status=result.get("status", "ok"))
                if not result["results"]:
                    raise RuntimeError(f"{name} returned no documentation ({result.get('status', 'no_results')})")
        first = next((task for task in tasks if task["source_status"] == "pilot"), None)
        if first is not None:
            emit("preflight_check_started", check="daytona_controls", task_id=first["id"])
            if failure := await control_failure(first, grade):
                emit("preflight_check_finished", check="daytona_controls", status="failed", **failure)
                raise GraderControlError(f"Daytona preflight control failed for {first['id']}: {failure['control']}")
            emit("preflight_check_finished", check="daytona_controls", status="passed")

    async def ask(task, model, trace):
        system = ("Return only a complete Python replacement for the editable file." if task.get("repo")
                  else "Return only a complete Python solution defining solve(value).")
        tools = ()
        if lookup := task.get("lookup"):
            tools = TOOLS
            guidance = ("Find the relevant official source using web search." if lookup["web"]
                        else f"Use Context7 to check the official {lookup['library']} documentation.")
            system = f"{SYSTEM}\n{guidance}\n{system}"
        return await chat_async(client, endpoint, os.environ["JUDGE_API_KEY"], model, render_prompt(task),
                                system=system, tools=tools, replay_reasoning=bool(tools),
                                request_timeout=request_timeout, tool_cache=tool_cache, trace=trace)

    async def grade(code, cases, repo, *, invariant_probe=False):
        return 0.0 if code is None else await score_candidate.remote.aio(
            code, cases, repo, TEACHER_GRADER_STARTUP_SECONDS, invariant_probe=invariant_probe
        )

    protocol = dict(status="collecting", teachers=models, tasks=len(tasks), processed=0, accepted=0,
                    samples_per_teacher=samples, concurrency=concurrency, minimum_accepted=minimum,
                    teacher_timeout_seconds=request_timeout, grader_startup_seconds=TEACHER_GRADER_STARTUP_SECONDS,
                    minimum_documentation=minimum_docs, native_tools=True, task_pack=task_pack,
                    tasks_sha256=hashlib.sha256(jsonl_text(tasks).encode()).hexdigest(),
                    candidate_tracks=dict(Counter(task["track"] for task in tasks)),
                    source_status=dict(Counter(task["source_status"] for task in tasks)),
                    base_model=MODEL, base_revision=REVISION, grader="daytona", grader_image=IMAGE)
    folder = ROOT / "datasets/sft" / run_id
    recovered = None
    if retry_run:
        protocol["retry_source_run"] = retry_run
        try:
            await halo.reload.aio()
            recovered = recover(folder.with_name(retry_run), tasks, protocol)
        except Exception as exc:
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "tasks.jsonl").write_text(jsonl_text(tasks))
            protocol.update(status="failed", phase="retry_source", error_type=type(exc).__name__,
                            updated_at=datetime.now(timezone.utc).isoformat())
            write_checkpoint(folder, [], [], protocol)
            await halo.commit.aio()
            raise
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency)) as client:
        return await collect(folder, tasks, models, samples, minimum, minimum_docs, concurrency, ask, grade,
                             halo.commit.aio, protocol, preflight, recovered,
                             recheck_negative_controls=recheck_negative_controls)


class GraderControlError(RuntimeError):
    pass


def validate_controls(task):
    from rewards import candidate_source

    language = task.get("language", "python")
    noop = {"python": "def solve(value): pass", "javascript": "module.exports = { solve() {} };",
            "typescript": "export function solve(_value: unknown): void {}",
            "java": "class EmptyFixture {}", "postgresql": "SELECT 1 WHERE false;",
            "go": "package main\nfunc main() {}", "rust": "fn solve(_: &Value) -> Value { Value::Null }",
            "sql": "SELECT 1;"}
    controls = ((task["reference"], 1.0), (task["incomplete"], 0.5),
                (noop[language], 0.0), ("invalid control {", 0.0))
    for source, expected in controls:
        reward = score(candidate_source(source, language), task["cases"], language, task.get("contract"))
        if reward != expected:
            raise GraderControlError(f"Grader control failed for {task['id']} (expected {expected}, got {reward})")


def load_grpo_pack(path):
    from rewards import CODING_LANGUAGES, load_pack

    tasks = load_pack(path, languages=CODING_LANGUAGES)
    if any(task.get("repo") or task.get("lookup") for task in tasks):
        raise ValueError("GRPO expects standalone code tasks with executable cases and no tool calls")
    return tasks


def load_repository_pack(path):
    from repository_grpo import validate_repo
    from rewards import CODING_LANGUAGES, load_pack, validate_pack

    tasks = load_pack(path, languages=CODING_LANGUAGES, repository=True)
    for task in tasks:
        if task.get("repo"):
            validate_repo(task)
        else:
            validate_pack([task], languages=CODING_LANGUAGES)
    return tasks


def prepare_batch(tasks, rows, model, weight, samples, *, tolerate_grader_errors=False):
    from rewards import candidate_source, final_reward

    tasks_by_id = {task["id"]: task for task in tasks}
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)
    if set(by_id) != set(tasks_by_id):
        raise RuntimeError("Incomplete generation batch")
    for rows_by_id in by_id.values():
        if len(rows_by_id) != samples or {row["seed"] for row in rows_by_id} != set(range(101, 101 + samples)):
            raise RuntimeError("Incomplete or duplicated rollouts")
    eligible = [row for row in rows if row["exact"]]
    def source_for(row):
        task = tasks_by_id[row["id"]]
        content = row["message"]["content"]
        if "driver" in task:
            from repository_grpo import repo_candidate

            return repo_candidate(content, task)
        return candidate_source(content, task.get("language", "python"))

    def grade_entry(entry):
        code, task = entry
        try:
            if "driver" in task:
                return score_repo(code, task)
            return score(code, task["cases"], task.get("language", "python"), task.get("contract"))
        except RuntimeError:
            if not tolerate_grader_errors:
                raise
            return None

    scoring = [(source_for(row), tasks_by_id[row["id"]]) for row in eligible]
    with ThreadPoolExecutor(max_workers=8) as pool:
        tests = list(pool.map(grade_entry, scoring))
    judge_positions = [index for index, reward in enumerate(tests) if reward == 1.0 and model]
    verdicts = {}
    for start in range(0, len(judge_positions), 32):
        positions = judge_positions[start:start + 32]
        inputs = [(tasks_by_id[eligible[i]["id"]]["prompt"], scoring[i][0]) for i in positions]
        verdicts.update(zip(positions, judge.remote(model, inputs), strict=True))
    scored, grader_errors = defaultdict(list), defaultdict(list)
    for index, (row, reward) in enumerate(zip(eligible, tests, strict=True)):
        if reward is None:
            grader_errors[row["id"]].append(row["seed"])
            continue
        verdict = verdicts.get(index)
        scored[row["id"]].append((row, reward, verdict, final_reward(reward, verdict, weight)))
    groups, audit = [], []
    for task in tasks:
        results = sorted(scored[task["id"]], key=lambda item: item[0]["seed"])
        rewards = [item[3] for item in results]
        # Discordant judge calls alone do not qualify an execution-tied group.
        keep = len(results) >= 2 and len({item[1] for item in results}) > 1
        audit.append(dict(id=task["id"], language=task.get("language", "python"), sampled=samples,
                          exact=len(results), kept=keep,
                          scores=[dict(seed=r["seed"], tests=t, judge=j, reward=v) for r, t, j, v in results]))
        if errors := grader_errors.get(task["id"]):
            audit[-1]["grader_error_seeds"] = errors
        if keep:
            groups.append(dict(prompt=[{"role": "user", "content": task["prompt"]}],
                               completions=[[item[0]["message"]] for item in results], rewards=rewards))
    return groups, audit


def jsonl_text(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def upload_json(run_id, files, stage="grpo"):
    with tempfile.TemporaryDirectory() as tmp, halo.batch_upload() as upload:
        for filename, content in files.items():
            path = Path(tmp) / filename
            data = jsonl_text(content) if filename.endswith(".jsonl") else json.dumps(content, indent=2)
            path.write_text(data)
            upload.put_file(path, f"/datasets/{stage}/{run_id}/{filename}")


def saved_grpo_file(run_id, filename):
    try:
        return b"".join(halo.read_file(f"/datasets/grpo/{run_id}/{filename}"))
    except FileNotFoundError:
        return None


def saved_grpo_rows(run_id, filename):
    data = saved_grpo_file(run_id, filename)
    return None if data is None else [json.loads(line) for line in data.splitlines()]


def save_candidate_pack(run_id, tasks):
    previous = saved_grpo_file(run_id, "candidate-tasks.jsonl")
    if previous is None:
        upload_json(run_id, {"candidate-tasks.jsonl": tasks})
    elif previous != jsonl_text(tasks).encode():
        raise ValueError("The resumed candidate pack differs from the original submission")


def save_scoring_settings(run_id, settings):
    previous = saved_grpo_file(run_id, "scoring-settings.json")
    if previous is None:
        upload_json(run_id, {"scoring-settings.json": settings})
    elif json.loads(previous) != settings:
        raise ValueError("The resumed scoring settings differ from the original submission")


def score_progress(run_id, offset, batch):
    prior = saved_grpo_rows(run_id, f"score-batch-{offset:06d}.jsonl")
    if prior is None:
        return None
    groups = saved_grpo_rows(run_id, f"groups-batch-{offset:06d}.jsonl")
    if ([row["id"] for row in prior] != [task["id"] for task in batch]
            or groups is None or sum(row["kept"] for row in prior) != len(groups)):
        raise ValueError(f"Scoring batch {offset} differs from the saved audit")
    return groups, prior


def distill_teacher(task_pack, tasks, gateway_models=(), samples=2):
    from daytona_grader import IMAGE
    from ergo_teacher import ENDPOINT, MAX_TOKENS, MODEL as TEACHER, REASONING_EFFORT
    from rewards import candidate_source

    models = gateway_models or (TEACHER,)
    prefix = "distill" if gateway_models else "ergo"
    run_id = datetime.now(timezone.utc).strftime(f"{prefix}-%Y%m%dT%H%M%S%fZ")
    print(f"Distillation run {run_id}", flush=True)
    requests = [(task, model, sample) for task in tasks for model in models for sample in range(samples)]
    training, audit = [], []
    passing, selected = Counter(), Counter()

    def evaluate(request):
        task, model, sample = request
        response = ask_gateway.remote(task["prompt"], model) if gateway_models else ask_teacher.remote(task["prompt"])
        code = candidate_source(response["answer"])
        reward = score(code, task["cases"])
        return code, {"id": task["id"], "teacher": model, "reported_model": response["reported_model"],
                      "sample": sample, "execution_reward": reward,
                            "finish_reason": response["finish_reason"], "usage": response["usage"]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = pool.map(evaluate, requests)
        for task in tasks:
            attempts = [next(results) for _ in range(len(models) * samples)]
            passed = [(code, row) for code, row in attempts if row["execution_reward"] == 1.0]
            passing.update(row["teacher"] for _, row in passed)
            if passed:
                code, row = min(passed, key=lambda item: selected[item[1]["teacher"]])
                training.append({"messages": [{"role": "user", "content": task["prompt"]},
                                              {"role": "assistant", "content": code}]})
                selected[row["teacher"]] += 1
                row["selected"] = True
            audit.extend(row for _, row in attempts)
    record = dict(teachers=models, teacher_endpoint="halo-secret:JUDGE_BASE_URL" if gateway_models else ENDPOINT,
                  teacher_attempts={model: len(tasks) * samples for model in models},
                  teacher_passes={model: passing[model] for model in models},
                  teacher_selected={model: selected[model] for model in models},
                  base_model=MODEL, base_revision=REVISION,
                  grader="daytona", grader_image=IMAGE, tasks=len(tasks), attempts=len(audit),
                  accepted=len(training), samples_per_teacher=samples,
                  reasoning_effort=None if gateway_models else REASONING_EFFORT,
                  max_completion_tokens=MAX_TOKENS, task_pack=Path(task_pack).name,
                  tasks_sha256=hashlib.sha256(jsonl_text(tasks).encode()).hexdigest(),
                  source_ids=sorted({task["source_id"] for task in tasks}),
                  training_sha256=hashlib.sha256(jsonl_text(training).encode()).hexdigest())
    upload_json(run_id, {"train.jsonl": training, "teacher-audit.jsonl": audit, "protocol.json": record}, stage="sft")
    print(f"Teachers produced {len(training)} usable demonstrations from {len(tasks)} tasks. Staged run {run_id}.")


def convert_sft(source_path, model, output_path, limit):
    from rewards import validate_pack
    from sft_author import source_instructions

    if not model or not output_path or limit < 1:
        raise ValueError("Conversion requires --author-model, --draft-pack and a positive --source-limit")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(output)
    sources = source_instructions(source_path, limit)
    drafted = author.starmap((model, source) for source in sources)
    accepted = []
    rejected = []
    for source, result in zip(sources, drafted, strict=True):
        task = result.get("task")
        if task is None:
            rejected.append(dict(source_id=source["source_id"], reason=result["rejection"]))
            continue
        try:
            validate_controls(task)
        except GraderControlError as exc:
            rejected.append(dict(source_id=source["source_id"], reason=str(exc)))
        else:
            accepted.append(task)
    stamp = datetime.now(timezone.utc).strftime("author-%Y%m%dT%H%M%S%fZ")
    upload_json(f"drafts/{stamp}", {"tasks.jsonl": accepted, "rejected.jsonl": rejected,
                                   "protocol.json": {"model": model, "sources": len(sources)}})
    print(f"{len(accepted)} drafts passed controls and {len(rejected)} were rejected. Audit: halo/datasets/grpo/drafts/{stamp}")
    validate_pack(accepted)
    with output.open("x") as file:
        file.writelines(json.dumps(task) + "\n" for task in accepted)
    print(f"Wrote {output}")


@app.function(image=trainer_image, gpu="H200", memory=98304, timeout=24 * 3600,
              volumes=gpu_volumes, env=gpu_env, secrets=[halo_secret])
def train(run_id, steps, epochs, wandb_project, resume, hub_model_id=""):
    from train_runtime import config_for, run

    folder = ROOT / "datasets/grpo" / run_id
    dataset = folder / "groups.jsonl"
    protocol = json.loads((folder / "protocol.json").read_text())
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != protocol["groups_sha256"]:
        raise ValueError("Scored dataset hash differs from its run protocol")
    checkpoint = ROOT / "checkpoints" / run_id
    first_config = folder / "train.yaml"
    config = config_for(MODEL, REVISION, dataset, checkpoint, run_id, steps, epochs, resume)
    config["max_prompt_length"] = protocol.get("max_prompt_tokens", config["max_prompt_length"])
    if "sources" in protocol:
        # Halo's placeholder test split leaves every row in the train split. This run uses external evaluation.
        config["dataset"] = str(dataset)
        config.pop("test_size")
    if resume:
        config = json.loads(first_config.read_text())
        config["resume_from_checkpoint"] = True
    elif first_config.exists():
        raise ValueError("This run already has a training config. Use --resume for a checkpoint.")
    elif protocol.get("sft_adapter"):
        config["kl_beta"] = 0.0
    run(config, folder, ROOT / "models" / run_id, wandb_project, halo, hub_model_id,
        initial_adapter=protocol.get("sft_adapter"))


def train_saved(run_id, steps, epochs, wandb_project, resume, hub_model_id=""):
    protocol_path = f"/datasets/grpo/{run_id}/protocol.json"
    protocol = json.loads(b"".join(halo.read_file(protocol_path)))
    if protocol["groups"] < 2:
        raise ValueError("At least two usable groups are needed for Halo's train/validation split")
    release = protocol.get("sft_adapter")
    staged = stage_student.remote(release["run_id"] if release and not resume else "")
    if release and not resume and staged["sft_adapter"]["files_sha256"] != release["files_sha256"]:
        raise ValueError("SFT adapter changed after scoring the rollout groups")
    print(json.dumps(staged), flush=True)
    train.remote(run_id, steps, epochs, wandb_project, resume, hub_model_id)


def check_corpus_task(task):
    try:
        if "driver" in task:
            check_repo_controls(task)
        else:
            validate_controls(task)
    except GraderControlError as exc:
        return {"id": task["id"], "status": "failed_controls", "reason": str(exc)}
    except RuntimeError as exc:
        return {"id": task["id"], "status": "grader_error", "reason": str(exc)}
    return {"id": task["id"], "status": "ready"}


def check_repo_controls(task):
    from repository_grpo import edits_from_value

    for name, expected in (("reference", 1.0), ("incomplete", 0.5)):
        reward = score_repo(edits_from_value(task[name], task), task)
        if reward != expected:
            raise GraderControlError(f"{task['id']} {name} control expected {expected}, got {reward}")
    repo = task["repo"]
    starter = {name: repo["files"][name] for name in repo["editable"]}
    if score_repo(starter, task) == 1.0:
        raise GraderControlError(f"{task['id']} starter passed all cases")


def prepare_corpus_driver(task, model):
    from repository_grpo import author_driver

    if not task.get("repo"):
        return task, {"id": task["id"], "status": "standalone"}
    try:
        driver = author_driver(task, model)
    except (RuntimeError, ValueError) as exc:
        return None, {"id": task["id"], "status": "adapter_error", "reason": str(exc)}
    return {**task, "driver": driver}, {"id": task["id"], "status": "prepared", "driver": driver}


def wait_for_corpus(run_id, deadline=None):
    if not run_id:
        return
    if deadline is None:
        deadline = time.monotonic() + 22 * 3600
    next_update = time.monotonic()
    while time.monotonic() < deadline:
        if saved_grpo_file(run_id, "protocol.json") is not None:
            return
        if time.monotonic() >= next_update:
            try:
                files = halo.listdir(f"/datasets/grpo/{run_id}")
            except FileNotFoundError:
                files = []
            prefixes = ("drivers-", "controls-", "rubrics-", "score-batch-")
            counts = {prefix[:-1]: sum(Path(file.path).name.startswith(prefix) for file in files)
                      for prefix in prefixes}
            print(f"Waiting for {run_id}. Saved batches {json.dumps(counts)}", flush=True)
            next_update = time.monotonic() + 300
        time.sleep(45)
    raise TimeoutError(f"No finished scoring protocol found for {run_id}")


def read_scored_run(run_id, grader):
    prefix = f"/datasets/grpo/{run_id}"
    protocol = json.loads(b"".join(halo.read_file(f"{prefix}/protocol.json")))
    data = b"".join(halo.read_file(f"{prefix}/groups.jsonl"))
    if (protocol["model"], protocol["revision"], protocol["grader"]) != (MODEL, REVISION, grader):
        raise ValueError(f"Unexpected checkpoint base or grader in {run_id}")
    if hashlib.sha256(data).hexdigest() != protocol["groups_sha256"]:
        raise ValueError(f"Group file changed for {run_id}")
    groups = [json.loads(line) for line in data.splitlines()]
    if len(groups) != protocol["groups"]:
        raise ValueError(f"Group count changed for {run_id}")
    return protocol, groups


def combine_scored_runs(shards, grader):
    merged = []
    prompts = set()
    sources = {}
    candidate_count = 0
    ready_count = 0
    max_prompt_tokens = 1024
    first = shards[0][1]
    for run_id, protocol, groups in shards:
        if not first["sft_adapter"] or any(protocol[key] != first[key] for key in ("sft_adapter", "samples")):
            raise ValueError(f"Incompatible rollout adapter or sample count in {run_id}")
        candidate_count += protocol["candidate_tasks"]
        ready_count += protocol["tasks"]
        max_prompt_tokens = max(max_prompt_tokens, protocol.get("max_prompt_tokens", 1024))
        sources[run_id] = {key: protocol[key] for key in ("candidate_tasks", "tasks", "groups", "groups_sha256")}
        for group in groups:
            prompt = " ".join(group["prompt"][0]["content"].split())
            rewards = group["rewards"]
            if prompt in prompts:
                raise ValueError(f"Duplicate training prompt in {run_id}")
            if (len(group["completions"]) != len(rewards) or len(set(rewards)) < 2
                    or any(not isfinite(reward) or not 0 <= reward <= 1 for reward in rewards)):
                raise ValueError(f"Invalid reward group in {run_id}")
            prompts.add(prompt)
            merged.append(group)
    protocol = dict(model=MODEL, revision=REVISION, sft_adapter=first["sft_adapter"], grader=grader,
                    sources=sources, samples=first["samples"], candidate_tasks=candidate_count,
                    tasks=ready_count, groups=len(merged), max_prompt_tokens=max_prompt_tokens,
                    groups_sha256=hashlib.sha256(jsonl_text(merged).encode()).hexdigest())
    return protocol, merged


@app.function(image=cpu_image, timeout=24 * 3600)
def train_after_scoring(run_id, dependencies, steps, epochs, project, hub_model_id):
    grader = "rubric_judge" if run_id.startswith("design-") else "daytona"
    if saved_grpo_file(run_id, "dependencies.json") is None:
        upload_json(run_id, {"dependencies.json": {"scoring_runs": dict(dependencies), "grader": grader,
                                                  "epochs": epochs, "steps": steps, "hub_model_id": hub_model_id}})
    if saved_grpo_file(run_id, "finished.json") is not None:
        return
    try:
        shards = []
        deadline = time.monotonic() + 22 * 3600
        for source_run, _ in dependencies:
            print(f"{run_id} waiting for scored dataset {source_run}", flush=True)
            wait_for_corpus(source_run, deadline)
            shards.append((source_run, *read_scored_run(source_run, grader)))
        protocol, groups = combine_scored_runs(shards, grader)
        previous = saved_grpo_file(run_id, "protocol.json")
        if previous is None:
            upload_json(run_id, {"groups.jsonl": groups, "protocol.json": protocol})
        elif json.loads(previous) != protocol:
            raise ValueError("Merged scoring protocol changed during training")
        print(f"{run_id} has {len(groups)} mixed groups from {protocol['candidate_tasks']} candidates", flush=True)
        if not groups:
            raise ValueError("No mixed reward groups are available for Halo")
        trainer = saved_grpo_file(run_id, "trainer.json")
        if trainer is None:
            release = protocol["sft_adapter"]
            staged = stage_student.remote(release["run_id"])
            if staged["sft_adapter"] != release:
                raise ValueError("The distilled adapter changed after rollout scoring")
            call = train.spawn(run_id, steps, epochs, project, False, hub_model_id)
            upload_json(run_id, {"trainer.json": {"function_call_id": call.object_id, "groups": len(groups)}})
            print(f"{run_id} submitted H200 training as {call.object_id}", flush=True)
        else:
            call = modal.FunctionCall.from_id(json.loads(trainer)["function_call_id"])
        call.get()
    except Exception as exc:
        if saved_grpo_file(run_id, "failure.json") is None:
            upload_json(run_id, {"failure.json": {"error": type(exc).__name__, "reason": str(exc)}})
        raise
    upload_json(run_id, {"finished.json": {"status": "training_finished", "groups": len(groups)}})


@app.function(image=(judge_image.add_local_file(HERE / "daytona_grader.py", "/root/daytona_grader.py", copy=True)
                     .add_local_file(HERE / "repository_grpo.py", "/root/repository_grpo.py", copy=True)),
              timeout=24 * 3600, secrets=[halo_secret])
def run_coding_corpus(run_id, tasks, task_pack, samples, sft_run, rollout_batch_tasks, rollout_max_batched_tokens,
                      repository_author="", after_score_run=""):
    """Qualify and score a standalone corpus independently of the local launcher."""
    from daytona_grader import IMAGE as DAYTONA_IMAGE
    from repository_grpo import repository_prompt

    save_candidate_pack(run_id, tasks)
    save_scoring_settings(run_id, dict(samples=samples, student=sft_run, batch=rollout_batch_tasks,
                                       batch_tokens=rollout_max_batched_tokens, repository_author=repository_author))
    candidate_count = len(tasks)
    if repository_author:
        prepared = []
        for offset in range(0, len(tasks), 24):
            batch = tasks[offset:offset + 24]
            filename = f"drivers-{offset:06d}.jsonl"
            entries = saved_grpo_rows(run_id, filename)
            if entries is None:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(lambda task: prepare_corpus_driver(task, repository_author), batch))
                entries = [entry for _, entry in results]
                upload_json(run_id, {filename: entries})
            for task, entry in zip(batch, entries, strict=True):
                if task["id"] != entry["id"]:
                    raise ValueError("Saved repository adapter ID differs from the task pack")
                if entry["status"] == "standalone":
                    prepared.append(task)
                elif entry["status"] == "prepared":
                    prepared.append({**task, "driver": entry["driver"]})
            print(f"{run_id} prepared {offset + len(batch)}/{candidate_count} repository adapters", flush=True)
        tasks = prepared
    wait_for_corpus(after_score_run)
    passed = []
    for offset in range(0, len(tasks), 24):
        batch = tasks[offset:offset + 24]
        filename = f"controls-{offset:06d}.jsonl"
        checks = saved_grpo_rows(run_id, filename)
        if checks is None:
            with ThreadPoolExecutor(max_workers=5) as pool:
                checks = list(pool.map(check_corpus_task, batch))
            upload_json(run_id, {filename: checks})
        if [check["id"] for check in checks] != [task["id"] for task in batch]:
            raise ValueError("Saved control IDs differ from the task pack")
        passed.extend(task for task, check in zip(batch, checks, strict=True) if check["status"] == "ready")
        print(f"{run_id} checked {offset + len(batch)}/{len(tasks)} tasks, {len(passed)} ready", flush=True)
    if not passed:
        raise GraderControlError(f"No tasks passed the saved control checks for {run_id}")
    if saved_grpo_file(run_id, "tasks.jsonl") is None:
        upload_json(run_id, {"tasks.jsonl": passed})
    staged = stage_student.remote(sft_run)
    release = staged["sft_adapter"]
    max_prompt_tokens = 4608 if repository_author else 1024
    rollout = Rollout(snapshot=staged["snapshot"], max_batched_tokens=rollout_max_batched_tokens,
                      sft_release=json.dumps(release) if release else "", max_prompt_tokens=max_prompt_tokens)
    groups, audit = [], []
    for offset in range(0, len(passed), rollout_batch_tasks):
        batch = passed[offset:offset + rollout_batch_tasks]
        batch = [{**task, "prompt": repository_prompt(task)} if "driver" in task else task for task in batch]
        completed = score_progress(run_id, offset, batch)
        if completed is None:
            prompts = [{"id": task["id"], "prompt": task["prompt"]} for task in batch]
            rows = saved_grpo_rows(run_id, f"rollouts/{offset:06d}.jsonl")
            if rows is None:
                rows = rollout.generate.remote(run_id, offset, prompts, samples)
            batch_groups, batch_audit = prepare_batch(batch, rows, "", 0, samples, tolerate_grader_errors=True)
            upload_json(run_id, {f"groups-batch-{offset:06d}.jsonl": batch_groups,
                                 f"score-batch-{offset:06d}.jsonl": batch_audit})
        else:
            batch_groups, batch_audit = completed
        groups.extend(batch_groups)
        audit.extend(batch_audit)
        print(f"{run_id} scored {offset + len(batch)}/{len(passed)} tasks, {len(groups)} mixed groups", flush=True)
    protocol = dict(model=MODEL, revision=REVISION, sft_adapter=release, judge_model="", judge_weight=0,
                    grader="daytona", grader_image=DAYTONA_IMAGE, task_pack=task_pack,
                    candidate_tasks=candidate_count, tasks=len(passed), samples=samples, groups=len(groups),
                    max_prompt_tokens=max_prompt_tokens, repository_author=repository_author,
                    tasks_by_language=dict(Counter(task.get("language", "python") for task in passed)),
                    groups_sha256=hashlib.sha256(jsonl_text(groups).encode()).hexdigest())
    upload_json(run_id, {"groups.jsonl": groups, "audit.jsonl": audit, "protocol.json": protocol})
    return protocol


@app.function(image=judge_image.add_local_file(HERE / "design_rewards.py", "/root/design_rewards.py", copy=True),
              timeout=24 * 3600, secrets=[halo_secret])
def run_design_corpus(run_id, tasks, samples, sft_run, author, judge_model, rollout_batch_tasks,
                      rollout_max_batched_tokens):
    from design_rewards import calibrate, score_design_batch

    save_candidate_pack(run_id, tasks)
    save_scoring_settings(run_id, dict(samples=samples, student=sft_run, batch=rollout_batch_tasks,
                                       batch_tokens=rollout_max_batched_tokens, author=author, judge=judge_model))
    qualified = saved_grpo_rows(run_id, "tasks.jsonl")
    qualified_ids = {task["id"] for task in qualified} if qualified is not None else None
    ready, rubrics = [], {}
    for offset in range(0, len(tasks), 8):
        batch = tasks[offset:offset + 8]
        filename = f"rubrics-{offset:06d}.jsonl"
        calibration = saved_grpo_rows(run_id, filename)
        if calibration is None:
            with ThreadPoolExecutor(max_workers=8) as pool:
                calibration = list(pool.map(lambda task: calibrate(task, author, judge_model), batch))
            upload_json(run_id, {filename: calibration})
        elif any(row["status"] == "rubric_error" for row in calibration):
            filename = f"rubric-retry-{offset:06d}.jsonl"
            repaired = saved_grpo_rows(run_id, filename)
            if repaired is None and qualified is None:
                retries = [task for task, row in zip(batch, calibration, strict=True) if row["status"] == "rubric_error"]
                with ThreadPoolExecutor(max_workers=8) as pool:
                    repaired = list(pool.map(lambda task: calibrate(task, author, judge_model), retries))
                upload_json(run_id, {filename: repaired})
            by_id = {row["id"]: row for row in repaired or []}
            calibration = [by_id.get(row["id"], row) for row in calibration]
        if [row["id"] for row in calibration] != [task["id"] for task in batch]:
            raise ValueError("Saved rubric IDs differ from the task pack")
        for task, result in zip(batch, calibration, strict=True):
            if result["status"] == "ready" and (qualified_ids is None or task["id"] in qualified_ids):
                ready.append(task)
                rubrics[task["id"]] = result["criteria"]
        print(f"{run_id} calibrated {offset + len(batch)}/{len(tasks)} design rubrics, {len(ready)} ready", flush=True)
    if not ready:
        raise RuntimeError("No design rubrics passed their calibration checks")
    if qualified is None:
        upload_json(run_id, {"tasks.jsonl": ready})
    elif qualified != ready:
        raise ValueError("Saved design scoring tasks differ from the restored calibration")
    staged = stage_student.remote(sft_run)
    release = staged["sft_adapter"]
    rollout = Rollout(snapshot=staged["snapshot"], max_batched_tokens=rollout_max_batched_tokens,
                      sft_release=json.dumps(release) if release else "")
    groups, audit = [], []
    for offset in range(0, len(ready), rollout_batch_tasks):
        batch = ready[offset:offset + rollout_batch_tasks]
        completed = score_progress(run_id, offset, batch)
        if completed is None:
            prompts = [{key: task[key] for key in ("id", "prompt")} for task in batch]
            rows = saved_grpo_rows(run_id, f"rollouts/{offset:06d}.jsonl")
            if rows is None:
                rows = rollout.generate.remote(run_id, offset, prompts, samples)
            batch_groups, batch_audit = score_design_batch(batch, rows, rubrics, judge_model, samples)
            upload_json(run_id, {f"groups-batch-{offset:06d}.jsonl": batch_groups,
                                 f"score-batch-{offset:06d}.jsonl": batch_audit})
        else:
            batch_groups, batch_audit = completed
        groups.extend(batch_groups)
        audit.extend(batch_audit)
        print(f"{run_id} scored {offset + len(batch)}/{len(ready)} designs, {len(groups)} mixed groups", flush=True)
    protocol = dict(model=MODEL, revision=REVISION, sft_adapter=release, grader="rubric_judge",
                    rubric_author=author, judge_model=judge_model, samples=samples,
                    candidate_tasks=len(tasks), tasks=len(ready), groups=len(groups),
                    groups_sha256=hashlib.sha256(jsonl_text(groups).encode()).hexdigest())
    upload_json(run_id, {"groups.jsonl": groups, "audit.jsonl": audit, "protocol.json": protocol})
    return protocol


def load_design_pack(path):
    tasks = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not tasks or any(
        not isinstance(task, dict) or not {"id", "prompt", "reference"} <= task.keys()
        or not task.keys() <= {"id", "prompt", "reference", "replaces"}
        or any(not isinstance(task[key], str) or not task[key].strip() for key in ("id", "prompt", "reference"))
        for task in tasks
    ):
        raise ValueError("Use design training inputs with an ID, prompt and reference answer")
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate design ID")
    return tasks


@app.local_entrypoint()
def main(task_pack: str = "", judge_model: str = "", judge_weight: float = 0.1,
         wandb_project: str = "halo-coding-grpo", samples: int = 8, epochs: float = 1.0,
         steps: int = -1, score_only: bool = False, train_run: str = "", resume: bool = False,
         source_sft: str = "", author_model: str = "", draft_pack: str = "", source_limit: int = 12,
         smoke: bool = False, hub_model_id: str = "", teacher_only: bool = False,
         rollout_batch_tasks: int = 48, rollout_max_batched_tokens: int = 16384,
         check_sandbox: bool = False, sft_run: str = "", teacher_models: str = "", teacher_samples: int = 2,
         teacher_min_accepted: int = 0, teacher_min_docs: int = 0, teacher_concurrency: int = 8,
         teacher_timeout_seconds: int = TEACHER_TIMEOUT_SECONDS, teacher_retry_run: str = "",
         teacher_recheck_negative_controls: bool = False, corpus_score: bool = False, background: bool = False,
         design_pack: str = "", rubric_author: str = "", repository_author: str = "", after_score_run: str = "",
         train_after: str = "", resume_score_run: str = "", resume_wait_run: str = ""):
    from daytona_grader import IMAGE as DAYTONA_IMAGE
    from rewards import load_pack
    from sft_adapter import check_run_id

    if sft_run:
        check_run_id(sft_run)
        if check_sandbox or teacher_only or source_sft or train_run:
            raise ValueError("Use --sft-run when generating new student rollouts")
    if smoke and (task_pack or source_sft or train_run or resume):
        raise ValueError("--smoke selects the bundled task pack")
    if (teacher_models or teacher_min_accepted or teacher_min_docs or teacher_retry_run
            or teacher_recheck_negative_controls or teacher_timeout_seconds != TEACHER_TIMEOUT_SECONDS) and not teacher_only:
        raise ValueError("Use teacher settings with --teacher-only")
    if teacher_recheck_negative_controls and not teacher_retry_run:
        raise ValueError("Use --teacher-recheck-negative-controls with a saved --teacher-retry-run")
    if background and not (corpus_score or design_pack or train_after):
        raise ValueError("Use --background with corpus scoring or deferred training")
    if resume_wait_run and not train_after:
        raise ValueError("Use --resume-wait-run with --train-after")
    if corpus_score and (not task_pack or check_sandbox or teacher_only or source_sft or train_run or smoke
                         or judge_model or resume or hub_model_id):
        raise ValueError("Use --corpus-score with standalone coding tasks and a student checkpoint")
    if design_pack and (task_pack or corpus_score or check_sandbox or teacher_only or source_sft or train_run or smoke
                        or resume or hub_model_id or not rubric_author or not judge_model or rubric_author == judge_model):
        raise ValueError("Use --design-pack with distinct --rubric-author and --judge-model gateway IDs")
    if rubric_author and not design_pack:
        raise ValueError("Use --rubric-author with --design-pack")
    if (repository_author or after_score_run) and not corpus_score:
        raise ValueError("Use repository authoring and scoring dependencies with --corpus-score")
    if after_score_run and not re.fullmatch(r"coding-\d{8}T\d{12}Z", after_score_run):
        raise ValueError("Use an existing coding scoring run ID for --after-score-run")
    if resume_score_run:
        kind = "design-" if design_pack else "coding-"
        if (not (corpus_score or design_pack) or not re.fullmatch(SCORE_RUN_ID, resume_score_run)
                or not resume_score_run.startswith(kind) or after_score_run == resume_score_run):
            raise ValueError("Use --resume-score-run with the same corpus scoring mode and task pack")
        if saved_grpo_file(resume_score_run, "protocol.json") is not None:
            raise ValueError("Scoring already finished. Use --train-run to consume the saved results")
        if saved_grpo_file(resume_score_run, "candidate-tasks.jsonl") is None:
            raise ValueError("The supplied scoring run has no saved candidate pack")
    if check_sandbox:
        if teacher_only or source_sft or train_run or resume or score_only or judge_model:
            raise ValueError("Run --check-sandbox separately from generation or training")
        tasks = load_grpo_pack(task_pack or HERE / "smoke-tasks.jsonl")
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(validate_controls, tasks))
        print(f"Daytona grader controls passed for {len(tasks)} tasks.")
        return
    if teacher_only:
        if not task_pack or smoke or source_sft or train_run or resume or score_only or judge_model:
            raise ValueError("Use --teacher-only with a reviewed training --task-pack")
        models = tuple(name.strip() for name in teacher_models.split(",")) if teacher_models else ()
        if any(not name for name in models) or len(set(models)) != len(models) or not 1 <= teacher_samples <= 4:
            raise ValueError("Provide distinct comma-separated teacher model IDs and 1 to 4 samples per teacher")
        tasks = load_pack(task_pack)
        if any(task.get("track") for task in tasks):
            docs = sum(task.get("track") == "documentation" for task in tasks)
            if (not models or not 1 <= teacher_min_accepted <= len(tasks) or not 0 <= teacher_min_docs <= docs
                    or not 1 <= teacher_concurrency <= 16
                    or any(not (task.get("track") and task.get("source_status")) for task in tasks)):
                raise ValueError("Provide gateway models, valid acceptance thresholds and 1–16 workers")
            if not 30 <= teacher_timeout_seconds <= 900:
                raise ValueError("Use a teacher request timeout of 30 to 900 seconds")
            if teacher_retry_run and not re.fullmatch(r"distill-\d{8}T\d{12}Z", teacher_retry_run):
                raise ValueError("Use the saved distillation run ID for --teacher-retry-run")
            run_id = datetime.now(timezone.utc).strftime("distill-%Y%m%dT%H%M%S%fZ")
            print(f"Distillation run {run_id}: queued {len(tasks)} tasks; minimum {teacher_min_accepted} accepted",
                  flush=True)
            call = collect_teachers.spawn(run_id, tasks, models, teacher_samples, teacher_min_accepted,
                                          teacher_min_docs, teacher_concurrency, Path(task_pack).name,
                                          teacher_timeout_seconds, teacher_retry_run, teacher_recheck_negative_controls)
            print(f"Follow teacher logs with: modal app logs {app.app_id} --function-call {call.object_id} -f",
                  flush=True)
            result = call.get()
            print(json.dumps(result, indent=2), flush=True)
            if result["status"] != "ready":
                issues = ". ".join([*result["acceptance_issues"], *result.get("retry_capacity_issues", [])])
                raise RuntimeError(f"{run_id} did not qualify. {issues}. Saved to halo:/datasets/sft/{run_id}/failure.json")
            return
        if (teacher_min_accepted or teacher_min_docs or teacher_retry_run
                or teacher_timeout_seconds != TEACHER_TIMEOUT_SECONDS):
            raise ValueError("Use the scaled task pack for a retry, acceptance thresholds or a custom teacher timeout")
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(validate_controls, tasks))
        distill_teacher(task_pack, tasks, models, teacher_samples)
        return
    if source_sft:
        if task_pack or train_run or resume or score_only:
            raise ValueError("Run SFT conversion separately from scoring or training")
        convert_sft(source_sft, author_model, draft_pack, source_limit)
        return
    if not 2 <= samples <= 32 or not 0 <= judge_weight <= 0.25 or not isfinite(epochs) or epochs <= 0:
        raise ValueError("Invalid samples, judge weight or epochs")
    if steps != -1 and steps < 1:
        raise ValueError("Use --steps -1 for epochs, or a positive optimizer step count")
    if rollout_batch_tasks < 1 or rollout_max_batched_tokens < 4096:
        raise ValueError("Provide a positive rollout batch size and a token budget of at least 4096")
    if train_after:
        if (task_pack or corpus_score or design_pack or score_only or judge_model or resume or train_run
                or smoke or sft_run or not hub_model_id):
            raise ValueError("Use --train-after with --hub-model-id and optimization settings")
        dependencies = [entry.split("@") for entry in train_after.split(",")]
        if any(len(entry) != 2 or not re.fullmatch(SCORE_RUN_ID, entry[0])
               or not re.fullmatch(r"fc-[A-Za-z0-9]+", entry[1]) for entry in dependencies):
            raise ValueError("Provide comma-separated scoring run IDs with their Modal call IDs as run-id@fc-id")
        kinds = {run.split("-", 1)[0] for run, _ in dependencies}
        if len(kinds) != 1 or len({run for run, _ in dependencies}) != len(dependencies):
            raise ValueError("Use distinct dependencies with one type of reward")
        kind = kinds.pop()
        run_id = resume_wait_run or datetime.now(timezone.utc).strftime(f"{kind}-%Y%m%dT%H%M%S%fZ")
        if resume_wait_run:
            if not re.fullmatch(SCORE_RUN_ID, run_id) or not run_id.startswith(f"{kind}-"):
                raise ValueError("Provide the waiting training run ID")
            receipt = saved_grpo_file(run_id, "dependencies.json")
            if receipt is None or saved_grpo_file(run_id, "protocol.json") is not None:
                raise ValueError("Only a waiting coordinator with saved dependencies can be resumed")
            previous = json.loads(receipt)
            if (set(previous["scoring_runs"]) != {source for source, _ in dependencies}
                    or (previous["epochs"], previous["steps"], previous["hub_model_id"]) != (epochs, steps, hub_model_id)):
                raise ValueError("Use the original scoring runs and training settings")
        call = train_after_scoring.spawn(run_id, dependencies, steps, epochs, wandb_project, hub_model_id)
        print(f"GRPO training {run_id} queued at halo:/datasets/grpo/{run_id}", flush=True)
        print(f"Follow training logs with: modal app logs {app.app_id} --function-call {call.object_id} -f", flush=True)
        if not background:
            call.get()
        return
    if corpus_score or design_pack:
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        if design_pack:
            run_id = resume_score_run or f"design-{now}"
            tasks = load_design_pack(design_pack)
            call = run_design_corpus.spawn(run_id, tasks, samples, sft_run, rubric_author, judge_model,
                                           rollout_batch_tasks, rollout_max_batched_tokens)
        else:
            run_id = resume_score_run or f"coding-{now}"
            tasks = load_repository_pack(task_pack) if repository_author else load_grpo_pack(task_pack)
            call = run_coding_corpus.spawn(run_id, tasks, Path(task_pack).name, samples, sft_run,
                                           rollout_batch_tasks, rollout_max_batched_tokens, repository_author,
                                           after_score_run)
        print(f"GRPO scoring {run_id} submitted for {len(tasks)} candidates to halo:/datasets/grpo/{run_id}",
              flush=True)
        print(f"Follow scoring logs with: modal app logs {app.app_id} --function-call {call.object_id} -f", flush=True)
        if not background:
            print(json.dumps(call.get(), indent=2), flush=True)
        return
    if train_run:
        if task_pack or score_only or not re.fullmatch(SCORE_RUN_ID, train_run):
            raise ValueError("Use a valid saved --train-run without --task-pack or --score-only")
        train_saved(train_run, steps, epochs, wandb_project, resume, hub_model_id)
        return
    if smoke:
        task_pack = str(HERE / "smoke-tasks.jsonl")
    if not task_pack or resume:
        raise ValueError("Provide --task-pack with graded coding tasks, or --train-run to train previously scored data")
    if not judge_model and judge_weight:
        if smoke:
            judge_weight = 0
        else:
            raise ValueError("Set --judge-model or use --judge-weight 0 for execution-only grading")
    if not judge_weight:
        judge_model = ""
    tasks = load_grpo_pack(task_pack)
    if judge_model:
        probe = judge.remote(judge_model, [("Return the input unchanged.", "def solve(value): return value")])
        if probe != [True]:
            raise RuntimeError("Judge rejected the known-good preflight")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(validate_controls, tasks))
    run_id = datetime.now(timezone.utc).strftime("coding-%Y%m%dT%H%M%S%fZ")
    print(f"GRPO run {run_id}", flush=True)
    upload_json(run_id, {"tasks.jsonl": tasks})
    staged = stage_student.remote(sft_run)
    print(json.dumps(staged), flush=True)
    release = staged["sft_adapter"]
    rollout = Rollout(snapshot=staged["snapshot"], max_batched_tokens=rollout_max_batched_tokens,
                      sft_release=json.dumps(release) if release else "")
    audited = []
    for offset in range(0, len(tasks), rollout_batch_tasks):
        batch = tasks[offset:offset + rollout_batch_tasks]
        prompts = [{"id": task["id"], "prompt": task["prompt"]} for task in batch]
        audited.append((batch, rollout.generate.remote(run_id, offset, prompts, samples)))
    groups, audit = [], []
    for offset, (batch, rows) in enumerate(audited):
        batch_groups, batch_audit = prepare_batch(batch, rows, judge_model, judge_weight, samples)
        groups.extend(batch_groups)
        audit.extend(batch_audit)
        upload_json(run_id, {f"score-batch-{offset:06d}.jsonl": batch_audit})
    protocol = dict(model=MODEL, revision=REVISION, judge_model=judge_model, judge_weight=judge_weight,
                    sft_adapter=release,
                    grader="daytona", grader_image=DAYTONA_IMAGE, load_format="runai_streamer",
                    model_staging_seconds=staged["seconds"],
                    rollout_batch_tasks=rollout_batch_tasks, rollout_max_batched_tokens=rollout_max_batched_tokens,
                    samples=samples, tasks=len(tasks), groups=len(groups), seed_start=101,
                    temperature=0.8, top_p=0.95, max_output_tokens=2048,
                    tasks_by_language=dict(Counter(task.get("language", "python") for task in tasks)),
                    task_pack=Path(task_pack).name, source_ids=sorted({task["source_id"] for task in tasks}),
                    groups_sha256=hashlib.sha256(jsonl_text(groups).encode()).hexdigest())
    upload_json(run_id, {"groups.jsonl": groups, "audit.jsonl": audit, "protocol.json": protocol})
    print(f"Kept {len(groups)} of {len(tasks)} groups for {run_id}", flush=True)
    if not score_only:
        if len(groups) < 2:
            raise ValueError("At least two usable groups are needed for Halo's train/validation split")
        train.remote(run_id, steps, epochs, wandb_project, False, hub_model_id)
