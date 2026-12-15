"""Resolve the exact student checkpoint before allocating the evaluation GPU."""

import hashlib
import json
import re
from pathlib import Path

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
RUN_PATTERNS = {
    "sft": r"sft-\d{8}T\d{12}Z",
    "distill": r"(?:ergo|distill)-\d{8}T\d{12}Z",
    "grpo": r"coding-\d{8}T\d{12}Z",
}


def validate_selection(stage, run_id):
    if stage == "base" and not run_id:
        return
    if stage not in RUN_PATTERNS or not re.fullmatch(RUN_PATTERNS[stage], run_id):
        raise ValueError("Use --stage base alone, or provide the matching trained --checkpoint-run")


def grpo_release(root, run_id):
    from sft_adapter import ADAPTER_FILES, fingerprints

    folder = root / "datasets/grpo" / run_id
    adapter = root / "models" / run_id
    protocol = json.loads((folder / "protocol.json").read_text())
    summary = json.loads((adapter / "training_summary.json").read_text())
    config = json.loads((adapter / ADAPTER_FILES[0]).read_text())
    if (protocol["model"] != MODEL or protocol["revision"] != REVISION
            or config["peft_type"] != "LORA" or config["r"] != 8
            or summary["adapter_changed"] is not True or summary["steps"] < 1):
        raise ValueError("The GRPO run does not contain a completed GPT-OSS-20B rank-8 adapter")
    receipts = folder / "hub-uploads.jsonl"
    if not receipts.is_file():
        raise ValueError("The GRPO run needs a successful Hugging Face adapter upload")
    for line in reversed(receipts.read_text().splitlines()):
        row = json.loads(line)
        if row["artifact"] == "adapter" and row["status"] == "uploaded":
            return dict(repo_id=row["repo"], revision=row["revision"], subfolder=f"runs/{run_id}/adapter",
                        path=str(adapter), files_sha256=fingerprints(adapter))
    raise ValueError("The GRPO run needs a successful Hugging Face adapter upload")


def resolve_checkpoint(root, cache, stage, run_id):
    from huggingface_hub import HfApi, hf_hub_download

    from sft_adapter import published_sft

    validate_selection(stage, run_id)
    if stage == "base":
        return dict(stage=stage, checkpoint=REVISION, repo_id=MODEL, adapter=None,
                    model=f"halo-base-{REVISION[:12]}")
    adapter = grpo_release(root, run_id) if stage == "grpo" else published_sft(root, run_id, MODEL, REVISION)
    repo_id, revision, subfolder = (adapter[key] for key in ("repo_id", "revision", "subfolder"))
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Evaluation requires an immutable Hugging Face commit")
    if HfApi().model_info(repo_id, revision=revision).private is not True:
        raise ValueError("The evaluation adapter must be in a private Hugging Face model repository")
    for filename, expected in adapter["files_sha256"].items():
        path = hf_hub_download(repo_id, filename, subfolder=subfolder, revision=revision, cache_dir=Path(cache) / "hub")
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Local {filename} differs from the verified Hugging Face commit")
    return dict(stage=stage, checkpoint=revision, repo_id=repo_id, run_id=run_id, subfolder=subfolder, adapter=adapter,
                model=f"halo-{stage}-{revision[:12]}")
