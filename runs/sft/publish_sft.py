"""Publish and verify an already-exported SFT adapter from the Modal volume."""

import json

from hub_artifacts import PrivateHubArtifacts
from sft_adapter import ADAPTER_FILES, inspect_sft


def publish(root, run_id, repo_id, base_model, base_revision, volume):
    folder, adapter, digests = inspect_sft(root, run_id, base_model, base_revision)
    publisher = PrivateHubArtifacts(repo_id, run_id, folder)
    publisher.publish(adapter, name="adapter")
    volume.commit()
    revision = publisher.uploaded.get("adapter")
    if not revision:
        raise RuntimeError(f"SFT adapter is saved on halo/models/{run_id}. Its Hub upload failed. See hub-uploads.jsonl.")
    subfolder = f"runs/{run_id}/adapter"
    expected = {f"{subfolder}/{name}" for name in ADAPTER_FILES}
    files = publisher.api.list_repo_files(repo_id, repo_type="model", revision=revision)
    if not expected <= set(files):
        raise RuntimeError("Hugging Face commit is missing the SFT adapter weights or config")
    record = dict(run_id=run_id, repo_id=repo_id, revision=revision, subfolder=subfolder, files_sha256=digests,
                  base_model=base_model, base_revision=base_revision,
                  url=f"https://huggingface.co/{repo_id}/tree/{revision}/{subfolder}")
    (folder / "hub-release.json").write_text(json.dumps(record, indent=2))
    volume.commit()

    receipts = (json.loads(line) for line in (folder / "hub-uploads.jsonl").read_text().splitlines())
    uploaded = {item["artifact"] for item in receipts if item["status"] == "uploaded" and item["repo"] == repo_id}
    for checkpoint in sorted((root / "checkpoints" / run_id).glob("checkpoint-*")):
        if checkpoint.name not in uploaded and (checkpoint / "trainer_state.json").is_file():
            publisher.publish(checkpoint)
    volume.commit()
    if publisher.pending:
        print("SFT adapter is on Hugging Face. Some checkpoint uploads are pending: " + ", ".join(publisher.pending),
              flush=True)
    return record
