"""Launch the full Halo release SFT phase on one Modal H200."""

import hashlib
import json
import re
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
GRPO = HERE.parent / "grpo"
ROOT = Path("/volumes/halo")
CACHE = "/volumes/huggingface-cache"
DATASET = "talaviyabhavik/halo-posttraining-release"
MODEL = "openai/gpt-oss-20b"
MODEL_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
RELEASE_HASH = "aaf8aa38dc893344d696d6dd9b5003a841d0199e6072f10e30f42d8b93bf30f0"
DESIGN_EVAL = "data/design_eval_prompts.jsonl"
DEFAULT_HUB_MODEL_ID = "talaviyabhavik/halo-gpt-oss-20b-sft"
app = modal.App("halo-release-sft")
halo = modal.Volume.from_name("halo", create_if_missing=True)
hub = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
secret = modal.Secret.from_name("halo-secret", required_keys=["HF_TOKEN", "WANDB_API_KEY"])
prep_image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.23.0")
              .add_local_file(HERE.parent / "model_cache.py", "/root/model_cache.py", copy=True)
              .add_local_file(GRPO / "sft_adapter.py", "/root/sft_adapter.py", copy=True)
              .add_local_file(HERE / "prepare_sft.py", "/root/prepare_sft.py", copy=True))
publish_image = (prep_image.add_local_file(HERE / "publish_sft.py", "/root/publish_sft.py", copy=True)
                 .add_local_file(HERE / "distillation_checks.py", "/root/distillation_checks.py", copy=True)
                 .add_local_file(GRPO / "hub_artifacts.py", "/root/hub_artifacts.py", copy=True))
trainer_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("huggingface_hub==1.23.0")
    .add_local_file(HERE / "sft_entry.py", "/opt/grpo/train.py", copy=True)
    .add_local_file(HERE / "distillation_checks.py", "/root/distillation_checks.py", copy=True)
    .add_local_file(HERE / "tool_call_labels.py", "/opt/grpo/tool_call_labels.py", copy=True)
    .add_local_file(GRPO / "train.py", "/opt/grpo/checkpoint_helpers.py", copy=True)
    .add_local_file(GRPO / "peft_warm_start.py", "/opt/grpo/peft_warm_start.py", copy=True)
    .add_local_file(GRPO / "sft_adapter.py", "/root/sft_adapter.py", copy=True)
    .add_local_file(GRPO / "train_runtime.py", "/root/train_runtime.py", copy=True)
    .add_local_file(GRPO / "hub_artifacts.py", "/root/hub_artifacts.py", copy=True)
    .run_commands(
        """python -c 'from huggingface_hub import HfApi, CommitOperationAdd'""",
        """PYTHONPATH=/workspace:/opt/grpo /usr/bin/python3 -c 'import torch, wandb; from scripts.training import sft'""",
    )
)
env = {"HF_HOME": CACHE, "HF_DATASETS_CACHE": str(ROOT / "datasets/hf"),
       "PYTHONPATH": "/workspace:/opt/grpo:/root"}
volumes = {str(ROOT): halo, CACHE: hub}


@app.function(image=prep_image, timeout=3600, volumes=volumes,
              env={"HF_HOME": CACHE, "HF_XET_HIGH_PERFORMANCE": "1"})
def stage_student(initial_sft_run=""):
    from model_cache import stage_model
    from sft_adapter import published_sft

    initial_adapter = published_sft(ROOT, initial_sft_run, MODEL, MODEL_REVISION) if initial_sft_run else None
    return {**stage_model(hub, CACHE, MODEL, MODEL_REVISION), "initial_adapter": initial_adapter}


@app.function(image=prep_image, secrets=[secret], timeout=1200, volumes={str(ROOT): halo})
def prepare_remote(run_id, revision):
    from huggingface_hub import HfApi, snapshot_download
    from prepare_sft import INPUTS, prepare

    resolved = HfApi().dataset_info(DATASET, revision=revision).sha
    if not resolved:
        raise RuntimeError("Hugging Face did not return a commit SHA")
    folder = ROOT / "datasets/sft" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    release = Path(snapshot_download(DATASET, repo_type="dataset", revision=resolved,
                                     allow_patterns=["manifest.json", DESIGN_EVAL, *INPUTS],
                                     local_dir=folder / "release"))
    if hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest() != RELEASE_HASH:
        raise ValueError("Hub manifest differs from the inventoried release. Inspect that revision before training.")
    staged = folder / "train.jsonl.partial"
    counts = prepare(release, staged)
    manifest = json.loads((release / "manifest.json").read_text())
    eval_payload = (release / DESIGN_EVAL).read_bytes()
    eval_hash = hashlib.sha256(eval_payload).hexdigest()
    if eval_hash != manifest["files"][DESIGN_EVAL]["sha256"]:
        raise ValueError("Held-out evaluation file differs from the release manifest")
    final = folder / "train.jsonl"
    staged.rename(final)
    record = {"dataset": DATASET, "dataset_revision": resolved, "manifest_sha256": RELEASE_HASH,
              "training_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
              "design_eval_sha256": eval_hash,
              "review_status_filter": None, "rows_by_status": counts,
              "base_model": MODEL, "base_revision": MODEL_REVISION}
    (folder / "protocol.json").write_text(json.dumps(record, indent=2))
    halo.commit()
    return record


def sft_config(run_id, training_file, steps, batch_size=4, gradient_accumulation_steps=2, native_tools=False):
    config = dict(model_name_or_path=MODEL, model_revision=MODEL_REVISION,
                dataset=[str(training_file)], conversation_field="messages",
                use_peft=True, lora_target_modules=["q_proj", "v_proj"], lora_r=8, lora_alpha=16,
                bf16=True, reset_sinks=False, attn_implementation="eager", moe_balancing="none",
                max_length=4096, packing=False, gradient_checkpointing=True,
                train_on_completions_only=True,
                assistant_message_template="<|start|>assistant<|channel|>final<|message|>",
                per_device_train_batch_size=batch_size, gradient_accumulation_steps=gradient_accumulation_steps,
                dataloader_num_workers=2, dataloader_persistent_workers=True, dataloader_pin_memory=True,
                dataset_num_proc=4,
                max_steps=steps, num_train_epochs=1.0, learning_rate=1e-4, seed=17,
                output_dir=str(ROOT / "checkpoints" / run_id), run_name=run_id,
                save_strategy="steps", save_steps=1000000, save_only_model=False,
                eval_strategy="no", generate_eval_examples=False, report_to="wandb",
                logging_nan_inf_filter=False, logging_steps=5, logging_first_step=True)
    if native_tools:
        config.update(tools_field="tools", max_length=6144)
    return config


@app.function(image=trainer_image, secrets=[secret], gpu="H200", cpu=8, memory=98304,
              timeout=24 * 3600, volumes=volumes, env=env)
def train_remote(run_id, steps, hub_model_id, batch_size, gradient_accumulation_steps, initial_adapter=None):
    from distillation_checks import record_stage, require_ready
    from train_runtime import run

    folder = ROOT / "datasets/sft" / run_id
    training = folder / "train.jsonl"
    record = json.loads((folder / "protocol.json").read_text())
    if hashlib.sha256(training.read_bytes()).hexdigest() != record["training_sha256"]:
        raise ValueError("Staged SFT dataset differs from its recorded hash")
    adapter = ROOT / "models" / run_id
    if (adapter / "training_summary.json").exists():
        raise ValueError("This run already finished. Use --publish-only to upload its adapter.")
    distillation = run_id.startswith(("ergo-", "distill-"))
    if distillation:
        require_ready(record, run_id)
    config = sft_config(run_id, training, steps, batch_size, gradient_accumulation_steps,
                        native_tools=record.get("native_tools", False))
    record.update(batch_size=batch_size, gradient_accumulation_steps=gradient_accumulation_steps,
                  effective_batch_size=batch_size * gradient_accumulation_steps, hub_model_id=hub_model_id,
                  initial_adapter=initial_adapter)
    (folder / "protocol.json").write_text(json.dumps(record, indent=2))
    with record_stage(folder, "training", halo.commit) if distillation else nullcontext():
        run(config, folder, adapter, "halo-coding-sft", halo, hub_model_id,
            publish_final=False, initial_adapter=initial_adapter,
            extra_env={"HALO_SFT_NATIVE_TOOLS": "1"} if record.get("native_tools") else None)


@app.function(image=publish_image, secrets=[modal.Secret.from_name("halo-secret", required_keys=["HF_TOKEN"])],
              timeout=3600, volumes={str(ROOT): halo})
def publish_remote(run_id, hub_model_id):
    from distillation_checks import record_stage
    from publish_sft import publish

    folder = ROOT / "datasets/sft" / run_id
    distillation = run_id.startswith(("ergo-", "distill-")) and folder.is_dir()
    with record_stage(folder, "publish", halo.commit) if distillation else nullcontext():
        return publish(ROOT, run_id, hub_model_id, MODEL, MODEL_REVISION, halo)


@app.local_entrypoint()
def main(dataset_revision: str = "main", steps: int = -1, prepare_only: bool = False,
         staged_run: str = "", hub_model_id: str = DEFAULT_HUB_MODEL_ID, batch_size: int = 4,
         gradient_accumulation_steps: int = 2, publish_only: bool = False, initial_sft_run: str = ""):
    run_pattern = r"(?:sft|ergo|distill)-\d{8}T\d{12}Z"
    if initial_sft_run and (prepare_only or publish_only or not staged_run.startswith(("distill-", "ergo-"))
                            or not re.fullmatch(run_pattern, initial_sft_run) or initial_sft_run == staged_run):
        raise ValueError("Use --initial-sft-run with a separate published run and staged teacher answers")
    if not prepare_only and not hub_model_id.strip():
        raise ValueError("Provide a private Hugging Face model repository")
    if publish_only:
        if not re.fullmatch(run_pattern, staged_run) or prepare_only:
            raise ValueError("Use --publish-only with --staged-run and a completed SFT run ID")
        print(json.dumps(publish_remote.remote(staged_run, hub_model_id), indent=2), flush=True)
        return
    if min(batch_size, gradient_accumulation_steps) < 1:
        raise ValueError("Batch size and gradient accumulation steps must be positive")
    if steps != -1 and steps < 1:
        raise ValueError("Use --steps -1 for one epoch or a positive step count")
    if staged_run:
        if prepare_only or not re.fullmatch(run_pattern, staged_run):
            raise ValueError("Provide a valid staged run ID to train")
        run_id = staged_run
        if run_id.startswith("distill-") and not initial_sft_run:
            raise ValueError("Use --initial-sft-run to continue the published SFT adapter")
        if run_id.startswith(("ergo-", "distill-")):
            from distillation_checks import require_ready

            protocol = json.loads(b"".join(halo.read_file(f"/datasets/sft/{run_id}/protocol.json")))
            require_ready(protocol, run_id)
    else:
        run_id = datetime.now(timezone.utc).strftime("sft-%Y%m%dT%H%M%S%fZ")
        print(f"SFT run {run_id}", flush=True)
        print(json.dumps(prepare_remote.remote(run_id, dataset_revision), indent=2), flush=True)
    if not prepare_only:
        staged = stage_student.remote(initial_sft_run)
        print(json.dumps(staged), flush=True)
        train_remote.remote(run_id, steps, hub_model_id, batch_size, gradient_accumulation_steps, staged["initial_adapter"])
        print(json.dumps(publish_remote.remote(run_id, hub_model_id), indent=2), flush=True)
