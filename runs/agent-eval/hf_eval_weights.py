"""Resolve the same pinned base and published adapters without a Modal volume."""

import json
import re
import shutil
from pathlib import Path

from eval_checkpoint import MODEL, REVISION, validate_selection
from sft_adapter import fingerprints

CACHE_MOUNT = Path("/volumes/huggingface-cache")


def verify_base(snapshot):
    if not (snapshot / "config.json").is_file() or not list(snapshot.glob("*.safetensors")):
        raise RuntimeError("The pinned snapshot is missing its config or safetensors weights")
    return snapshot


def download_base():
    from huggingface_hub import snapshot_download

    return verify_base(Path(snapshot_download(MODEL, revision=REVISION, ignore_patterns=["original/*"])))


def cache_directory():
    if not CACHE_MOUNT.is_dir():
        raise RuntimeError("Mount the Hugging Face model cache bucket")
    return CACHE_MOUNT / "openai--gpt-oss-20b" / REVISION


def cached_base():
    folder = cache_directory()
    ready = folder / "ready.json"
    if not ready.is_file():
        raise RuntimeError("Prepare this model cache with --prepare-model before starting a GPU evaluation")
    receipt = json.loads(ready.read_text())
    if receipt["model"] != MODEL or receipt["revision"] != REVISION or not re.fullmatch(
        r"hf-cache-\d{8}T\d{12}Z", receipt["snapshot"]
    ):
        raise ValueError("The model cache receipt does not identify the pinned snapshot")
    snapshot = folder / receipt["snapshot"]
    for name, size in receipt["file_sizes"].items():
        path = snapshot / name
        if Path(name).name != name or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"The pinned model cache is incomplete ({name})")
    return verify_base(snapshot)


def prepare_base(run_id):
    folder = cache_directory()
    if (folder / "ready.json").is_file():
        return cached_base()
    snapshot = download_base()
    target = folder / run_id
    target.mkdir(parents=True, exist_ok=False)
    sizes = {}
    for source in sorted(snapshot.iterdir()):
        if source.is_file():
            shutil.copyfile(source, target / source.name)
            sizes[source.name] = source.stat().st_size
    verify_base(target)
    (folder / "ready.json").write_text(json.dumps(dict(model=MODEL, revision=REVISION,
                                                      snapshot=run_id, file_sizes=sizes), indent=2))
    return cached_base()


def resolve_adapter(config):
    stage = config["stage"]
    run_id = config["checkpoint_run"]
    validate_selection(stage, run_id)
    if stage == "base":
        return dict(stage=stage, checkpoint=REVISION, repo_id=MODEL, adapter=None,
                    model=f"halo-base-{REVISION[:12]}")

    from huggingface_hub import HfApi, snapshot_download

    repo_id, revision = config["adapter_repo"], config["adapter_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The adapter requires an immutable Hugging Face commit")
    info = HfApi().model_info(repo_id, revision=revision)
    if info.private is not True or info.sha != revision:
        raise ValueError("Expected the specified immutable commit in a private model repository")
    prefix = f"runs/{run_id}"
    subfolder = f"{prefix}/adapter"
    snapshot = Path(snapshot_download(repo_id, revision=revision, allow_patterns=[
        f"{prefix}/protocol.json", f"{subfolder}/adapter_config.json",
        f"{subfolder}/adapter_model.safetensors", f"{subfolder}/training_summary.json",
    ]))
    adapter = snapshot / subfolder
    protocol = json.loads((snapshot / prefix / "protocol.json").read_text())
    summary = json.loads((adapter / "training_summary.json").read_text())
    lora = json.loads((adapter / "adapter_config.json").read_text())
    source_model, source_revision = ("model", "revision") if stage == "grpo" else ("base_model", "base_revision")
    if (protocol[source_model] != MODEL or protocol[source_revision] != REVISION
            or summary["adapter_changed"] is not True or summary["steps"] < 1
            or lora["peft_type"] != "LORA" or lora["r"] != 8 or lora["lora_alpha"] != 16
            or set(lora["target_modules"]) != {"q_proj", "v_proj"}):
        raise ValueError("The Hub commit does not contain the expected completed GPT-OSS-20B adapter")
    release = dict(path=str(adapter), files_sha256=fingerprints(adapter))
    return dict(stage=stage, checkpoint=revision, repo_id=repo_id, run_id=run_id, subfolder=subfolder,
                adapter=release, model=f"halo-{stage}-{revision[:12]}")
