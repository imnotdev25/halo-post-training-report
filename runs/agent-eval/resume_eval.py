"""Seed a fresh Harbor attempt with only verified scores from a prior run."""

import json
import re

JOB_NAME = "coding-smoke"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2))


def save_interrupted_attempt(folder):
    history = folder / "interrupted-attempts"
    history.mkdir(exist_ok=True)
    attempt = history / f"{len(list(history.iterdir())) + 1:04d}"
    attempt.mkdir()
    for entry in list(folder.iterdir()):
        if entry != history:
            entry.rename(attempt / entry.name)
    return attempt


def latest_resume_source(folder):
    history = folder / "interrupted-attempts"
    if history.is_dir():
        required = ("suite.json", "protocol.json", f"{JOB_NAME}/config.json", f"{JOB_NAME}/result.json")
        for attempt in sorted(history.iterdir(), reverse=True):
            if all((attempt / path).is_file() for path in required):
                return attempt
    return None


def prepare_resume(source, folder, stage):
    from harbor.models.job.config import JobConfig
    from harbor.models.job.result import JobResult
    from harbor.models.trial.config import TrialConfig
    from harbor.models.trial.result import TrialResult

    source_job = source / JOB_NAME
    protocol = read_json(source / "protocol.json")
    job_config = JobConfig.model_validate_json((source_job / "config.json").read_text())
    summary = JobResult.model_validate_json((source_job / "result.json").read_text())
    if (protocol["stage"] != stage or protocol["sandbox_backend"] != "daytona"
            or len(job_config.agents) != 1 or job_config.n_samples != 1
            or job_config.agents[0].model_name != f"openai/{protocol['model']}"):
        raise ValueError("The retry source must use the same stage and a single Daytona trial per task")
    if not re.fullmatch(r"[0-9a-f]{40}", protocol["checkpoint"]):
        raise ValueError("The retry source needs an immutable checkpoint")
    job = folder / JOB_NAME
    job.mkdir()
    job_config.jobs_dir = folder
    (job / "config.json").write_text(job_config.model_dump_json(indent=2))
    retained = []
    for trial in sorted(source_job.iterdir()):
        result_path = trial / "result.json"
        if not trial.is_dir() or not result_path.is_file():
            continue
        result = TrialResult.model_validate_json(result_path.read_text())
        if result.exception_info is not None or not result.reward_valid or not result.finished_at:
            continue
        config_path = trial / "config.json"
        config = TrialConfig.model_validate_json(config_path.read_text())
        if config.agent != job_config.agents[0] or result.trial_name != trial.name or config.trial_name != trial.name:
            raise ValueError(f"Retained trial {trial.name} does not match its saved job")
        target = job / trial.name
        target.mkdir()
        (target / "config.json").write_bytes(config_path.read_bytes())
        (target / "result.json").write_bytes(result_path.read_bytes())
        retained.append(trial.name)
    remaining = summary.n_total_trials - len(retained)
    if remaining <= 0:
        raise ValueError("The source has no trials to retry")
    in_run_history = source.parent == folder / "interrupted-attempts"
    receipt = dict(source_run=folder.name if in_run_history else source.name,
                   checkpoint=protocol["checkpoint"], total_trials=summary.n_total_trials,
                   retained_trials=len(retained), trials_to_retry=remaining, retained_trial_names=retained)
    if in_run_history:
        receipt["source_attempt"] = str(source.relative_to(folder))
    write_json(folder / "resume.json", receipt)
    source_label = str(source.relative_to(folder.parent))
    print(f"Retained {len(retained)} scored trials from {source_label}. Retrying {remaining}.", flush=True)
    return receipt


def resume_command(folder, base_url, concurrency, harbor_cli):
    job = folder / JOB_NAME
    config_path = job / "config.json"
    config = read_json(config_path)
    config["agents"][0]["base_url"] = base_url
    config["n_concurrent_trials"] = concurrency
    write_json(config_path, config)
    for trial in read_json(folder / "resume.json")["retained_trial_names"]:
        path = job / trial / "config.json"
        trial_config = read_json(path)
        trial_config["agent"]["base_url"] = base_url
        write_json(path, trial_config)
    return [*harbor_cli, "jobs", "resume", "--job-path", str(job)]
