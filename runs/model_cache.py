"""Stage the pinned student checkpoint in the shared Hugging Face volume."""

import time
from pathlib import Path

def stage_model(volume, mount, model, revision):
    from huggingface_hub import snapshot_download

    start = time.monotonic()
    snapshot = Path(snapshot_download(model, revision=revision, token=False,
                                      cache_dir=Path(mount) / "hub",
                                      ignore_patterns=["original/*"]))
    if not (snapshot / "config.json").is_file() or not list(snapshot.glob("*.safetensors")):
        raise RuntimeError("Staged model is missing its config or safetensors weights")
    volume.commit()
    return {"snapshot": str(snapshot), "seconds": round(time.monotonic() - start, 2)}
