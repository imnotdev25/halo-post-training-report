"""Prepare frozen EvalPlus inputs on the dataset volume and score one sample per sandbox."""

import hashlib
import json
import pickle
import sys
from pathlib import Path

from evalplus.data import (
    get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash,
)
from evalplus.eval import PASS
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.evaluate import check_correctness, get_groundtruth


def prepare(suite, volume_root):
    root = volume_root / "datasets/evalplus/0.3.1"
    root.mkdir(parents=True, exist_ok=True)
    manifest = []
    dataset_config = json.loads(Path("/opt/bench/datasets.json").read_text())
    loaders = {"humaneval": (get_human_eval_plus, get_human_eval_plus_hash),
               "mbpp": (get_mbpp_plus, get_mbpp_plus_hash)}
    for dataset in dataset_config["datasets"]:
        name, version = dataset["id"], dataset["release"]
        loader, dataset_hash = loaders[name]
        problems = loader(version=version)
        source_hash = dataset_hash(version=version)
        if len(problems) != dataset["count"]:
            raise RuntimeError(f"Unexpected {name} {version} dataset size")
        ids = sorted(problems, key=lambda key: hashlib.sha256(key.encode()).digest())
        if suite == "smoke":
            ids = ids[:dataset_config["smoke_count_per_dataset"]]
        selected = {key: problems[key] for key in ids}
        subset_hash = hashlib.sha256((source_hash + "|".join(ids)).encode()).hexdigest()
        special = MBPP_OUTPUT_NOT_NONE_TASKS if name == "mbpp" else []
        directory = root / name / subset_hash
        directory.mkdir(parents=True, exist_ok=True)
        expected = get_groundtruth(selected, subset_hash, special)
        for key, problem in selected.items():
            index = len(manifest)
            payload = pickle.dumps((name, problem, expected[key]))
            digest = hashlib.sha256(payload).hexdigest()
            fixture = directory / f"{digest}.pkl"
            fixture.write_bytes(payload)
            manifest.append(dict(index=index, dataset=name, task_id=key,
                                 prompt=problem["prompt"], dataset_hash=source_hash,
                                 fixture=str(fixture.relative_to(volume_root)),
                                 fixture_hash=digest))
    (root / f"{suite}.json").write_text(json.dumps(manifest))


def grade():
    sample = json.loads(sys.stdin.readline())
    # The caller copies one hash-checked fixture into this isolated sandbox.
    dataset, problem, expected = pickle.loads(Path("/tmp/fixture.pkl").read_bytes())
    solution = sample.get("solution")
    if solution is None:
        solution = problem["prompt"] + problem["canonical_solution"]
    result = check_correctness(dataset, 0, problem, solution, expected, fast_check=True)
    base, plus = result["base"][0], result["plus"][0]
    print("GRADE " + json.dumps(dict(base_status=base, plus_status=plus,
                                     passed=base == PASS and plus == PASS)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        grade()
    elif len(sys.argv) == 3 and sys.argv[1] in {"full", "smoke"}:
        prepare(sys.argv[1], Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: worker.py [full|smoke VOLUME_ROOT]")
