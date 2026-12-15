"""Compare one-sample Harbor runs on trials with a verified reward on both sides."""

import json
from collections import defaultdict
from math import isfinite
from statistics import mean

from resume_eval import JOB_NAME


def read_trial_rewards(folder):
    datasets = defaultdict(dict)
    for result_path in (folder / JOB_NAME).glob("*/result.json"):
        trial = json.loads(result_path.read_text())
        if trial["exception_info"] is not None or not trial["reward_valid"] or not trial["finished_at"]:
            continue
        verifier = trial["verifier_result"] or {}
        reward = (verifier.get("rewards") or {}).get("reward")
        if type(reward) not in (int, float) or not isfinite(reward):
            continue
        scores = datasets[trial["source"]]
        task = trial["task_name"]
        if task in scores:
            raise ValueError(f"Multiple scored trials for {task}")
        scores[task] = trial["task_checksum"], reward
    return datasets


def compare_runs(distill, grpo):
    sections = ("suites", "harbor", "max_turns", "sandbox_backend", "sandbox_storage_mib", "concurrency")
    baseline, tuned = (json.loads((folder / "protocol.json").read_text()) for folder in (distill, grpo))
    if any(baseline[key] != tuned[key] for key in sections):
        raise ValueError("The benchmark protocols differ")
    serving_settings = ("gpu", "vllm", "max_model_len", "max_num_seqs", "command_format", "malformed_harmony")
    if any(baseline["serving"][key] != tuned["serving"][key] for key in serving_settings):
        raise ValueError("The serving protocols differ")

    baseline_scores, tuned_scores = (read_trial_rewards(folder) for folder in (distill, grpo))
    scores = {}
    for dataset in sorted(baseline_scores.keys() | tuned_scores.keys()):
        old, new = baseline_scores[dataset], tuned_scores[dataset]
        shared = sorted(task for task in old.keys() & new.keys() if old[task][0] == new[task][0])
        old_rewards = [old[task][1] for task in shared]
        new_rewards = [new[task][1] for task in shared]
        scores[dataset] = {
            "paired_trials": len(shared), "distill_scored": len(old), "grpo_scored": len(new),
            "distill_full_passes": old_rewards.count(1.0), "grpo_full_passes": new_rewards.count(1.0),
            "distill_mean_reward": mean(old_rewards) if shared else None,
            "grpo_mean_reward": mean(new_rewards) if shared else None,
        }
    return {"distill_run": distill.name, "distill_checkpoint": baseline["checkpoint"],
            "grpo_run": grpo.name, "grpo_checkpoint": tuned["checkpoint"], "benchmarks": scores}
