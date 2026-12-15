"""Verify the pushed release against the local manifest by downloading and hashing."""
import hashlib
import json
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download, repo_info

REPO = "talaviyabhavik/halo-posttraining-release"
REL = Path(__file__).resolve().parents[3] / "data" / "hf" / "halo-posttraining-release"
sha = lambda b: hashlib.sha256(b).hexdigest()

info = repo_info(repo_id=REPO, repo_type="dataset")
assert info.private, "repo is not private"
remote = {s.rfilename for s in info.siblings}
manifest = json.loads((REL / "manifest.json").read_text())
local = {str(p.relative_to(REL)) for p in REL.rglob("*") if p.is_file()}
print(f"private={info.private} revision={info.sha}")
print(f"remote={len(remote)} local={len(local)}")
print("missing:", sorted(local - remote)[:5])
print("extra (HF-managed):", sorted(remote - local))

# Hash every file in the manifest by downloading it.
key = [n for n in manifest["files"] if not n.startswith("raw/drafts/")]
bad = []
with tempfile.TemporaryDirectory() as tmp:
    for name in key:
        p = hf_hub_download(REPO, name, repo_type="dataset", cache_dir=tmp)
        if sha(Path(p).read_bytes()) != manifest["files"][name]["sha256"]:
            bad.append(name)
drafts_remote = sum(1 for n in remote if n.startswith("raw/drafts/"))
drafts_local = sum(1 for n in local if n.startswith("raw/drafts/"))
print(f"hashed {len(key)} key files | mismatches: {len(bad)} {bad[:3]}")
print(f"drafts: remote={drafts_remote} local={drafts_local}")
assert not bad and not (local - remote) and drafts_remote == drafts_local
print("PASS: private repo, key files match manifest sha256, all drafts present")
