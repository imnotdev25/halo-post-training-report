"""Mirror complete, locally persisted training artifacts to a private Hub model repo."""

import json
import os


class PrivateHubArtifacts:
    def __init__(self, repo_id, run_id, run_folder):
        from huggingface_hub import HfApi

        self.api = HfApi(token=os.environ["HF_TOKEN"])
        self.repo_id = repo_id
        self.run_prefix = f"runs/{run_id}"
        self.folder = run_folder
        self.pending = {}
        self.uploaded = {}
        self.api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        self._require_private()

    def _require_private(self):
        if self.api.model_info(self.repo_id).private is not True:
            raise ValueError("Checkpoint destination must be a private Hugging Face model repository")

    def publish(self, artifact, name=None):
        self.pending[name or artifact.name] = artifact
        for label, path in list(self.pending.items()):
            revision = self._try_publish(label, path)
            if revision:
                self.uploaded[label] = revision
                del self.pending[label]

    def _try_publish(self, name, path):
        from huggingface_hub import CommitOperationAdd

        try:
            self._require_private()
            files = sorted(file for file in path.rglob("*")
                           if file.is_file() and not file.is_symlink() and ".git" not in file.relative_to(path).parts)
            if not files:
                raise ValueError("No checkpoint files found")
            operations = [
                CommitOperationAdd(path_in_repo=f"{self.run_prefix}/{name}/{file.relative_to(path).as_posix()}",
                                   path_or_fileobj=str(file))
                for file in files
            ]
            for filename in ("protocol.json", "train.yaml", "resume.yaml", "metrics.jsonl", "train-gpu.csv"):
                file = self.folder / filename
                if file.is_file():
                    operations.append(CommitOperationAdd(path_in_repo=f"{self.run_prefix}/{filename}",
                                                         path_or_fileobj=file.read_bytes()))
            receipt = self.api.create_commit(self.repo_id, repo_type="model", operations=operations,
                                             commit_message=f"Save {self.run_prefix}/{name}")
            row = {"artifact": name, "repo": self.repo_id, "revision": receipt.oid, "status": "uploaded"}
        except Exception as exc:
            # Preserve local checkpoints across Hub failures and avoid logging credential-bearing errors.
            row = {"artifact": name, "repo": self.repo_id, "status": "pending", "error": type(exc).__name__}
        with (self.folder / "hub-uploads.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row) + "\n")
        print("Hub checkpoint " + json.dumps(row), flush=True)
        return row.get("revision")
