"""Identify and fingerprint the completed attention LoRA that SFT exports."""

import hashlib
import json
import re

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def check_run_id(run_id):
    if not re.fullmatch(r"(?:sft|ergo|distill)-\d{8}T\d{12}Z", run_id):
        raise ValueError("Provide a valid SFT or distillation run ID")


def fingerprints(adapter):
    return {name: hashlib.sha256((adapter / name).read_bytes()).hexdigest() for name in ADAPTER_FILES}


def inspect_sft(root, run_id, base_model, base_revision):
    check_run_id(run_id)
    folder = root / "datasets/sft" / run_id
    adapter = root / "models" / run_id
    protocol = json.loads((folder / "protocol.json").read_text())
    summary = json.loads((adapter / "training_summary.json").read_text())
    config = json.loads((adapter / ADAPTER_FILES[0]).read_text())
    if protocol["base_model"] != base_model or protocol["base_revision"] != base_revision:
        raise ValueError("SFT run used a different base model or revision")
    if summary["adapter_changed"] is not True or summary["steps"] < 1:
        raise ValueError("SFT run has no completed adapter update")
    if (config["base_model_name_or_path"] != base_model or config["peft_type"] != "LORA"
            or config["r"] != 8 or config["lora_alpha"] != 16
            or set(config["target_modules"]) != {"q_proj", "v_proj"}
            or config.get("modules_to_save") or config.get("rank_pattern") or config.get("alpha_pattern")
            or config.get("bias", "none") != "none" or config.get("use_dora") or config.get("use_rslora")):
        raise ValueError("SFT adapter differs from the supported rank-8 attention LoRA configuration")
    return folder, adapter, fingerprints(adapter)


def published_sft(root, run_id, base_model, base_revision):
    folder, adapter, digests = inspect_sft(root, run_id, base_model, base_revision)
    release = folder / "hub-release.json"
    if not release.is_file():
        raise ValueError(f"Publish {run_id} with the SFT launcher's --publish-only mode before starting GRPO")
    record = json.loads(release.read_text())
    if record["run_id"] != run_id or record["files_sha256"] != digests:
        raise ValueError("The local SFT adapter differs from the verified Hugging Face release")
    return {**record, "path": str(adapter)}
