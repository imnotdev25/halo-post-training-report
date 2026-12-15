"""Configuration and subprocess management for single-H200 Halo offline GRPO."""
import hashlib
import json
import os
import subprocess
from pathlib import Path


def config_for(model, revision, dataset, checkpoint_dir, run_id, steps, epochs, resume):
    config = dict(
        model_name_or_path=model, model_revision=revision, dataset=[str(dataset)],
        test_size=0.1, use_peft=True, lora_target_modules=["q_proj", "v_proj"],
        lora_r=8, lora_alpha=16, bf16=True, reset_sinks=False, attn_implementation="eager",
        max_steps=steps, num_train_epochs=epochs, seed=17, learning_rate=5e-5,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_prompt_length=1024, max_completion_length=2052, gradient_checkpointing=True,
        output_dir=str(checkpoint_dir), save_only_model=False, save_strategy="steps",
        save_steps=1000000, eval_strategy="no", generate_eval_examples=False, logging_steps=1, logging_first_step=True,
        logging_nan_inf_filter=False, report_to="wandb", run_name=run_id,
        remove_unused_columns=False, dataloader_num_workers=0,
    )
    if resume:
        config["resume_from_checkpoint"] = True
    return config


def run(config, folder, adapter, project, volume, hub_model_id="", *, publish_final=True, initial_adapter=None,
        extra_env=None):
    config_path = folder / ("resume.yaml" if config.get("resume_from_checkpoint") else "train.yaml")
    config_path.write_text(json.dumps(config, indent=2))
    volume.commit()
    publisher = None
    if hub_model_id:
        from hub_artifacts import PrivateHubArtifacts

        publisher = PrivateHubArtifacts(hub_model_id, config["run_name"], folder)
    env = dict(os.environ, HF_HUB_OFFLINE="1", HALO_ADAPTER_DIR=str(adapter), WANDB_PROJECT=project,
               HALO_METRICS_PATH=str(folder / "metrics.jsonl"),
               WANDB_LOG_MODEL="false", WANDB_DIR=str(folder), WANDB_WATCH="false",
               WANDB_RUN_ID=hashlib.sha256(config["run_name"].encode()).hexdigest()[:16],
               WANDB_RESUME="allow")
    env.update(extra_env or {})
    if initial_adapter and not config.get("resume_from_checkpoint"):
        env.update(HALO_SFT_ADAPTER=initial_adapter["path"],
                   HALO_SFT_ADAPTER_SHA256=json.dumps(initial_adapter["files_sha256"]))
    command = ["/usr/bin/python3", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
               "/opt/grpo/train.py", str(config_path)]
    gpu_args = ["nvidia-smi", "-i", "0", "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits", "--loop=1"]
    with (folder / "train-gpu.csv").open("a") as gpu_log, (folder / "train.log").open("a") as log:
        monitor = subprocess.Popen(gpu_args, stdout=gpu_log)
        try:
            with subprocess.Popen(command, cwd="/workspace", env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    if line.startswith("COMMIT_HALO_CHECKPOINT "):
                        log.flush()
                        gpu_log.flush()
                        volume.commit()
                        if publisher:
                            step = int(line.split()[1])
                            publisher.publish(Path(config["output_dir"]) / f"checkpoint-{step}")
                            volume.commit()
                status = proc.wait()
        finally:
            monitor.terminate()
            monitor.wait()
            log.flush()
            gpu_log.flush()
            volume.commit()
    if status:
        raise RuntimeError(f"Halo training exited with status {status}")
    if publisher and publish_final:
        publisher.publish(adapter, name="adapter")
        volume.commit()
        if publisher.pending:
            names = ", ".join(publisher.pending)
            raise RuntimeError(f"Training completed on Modal. Hugging Face uploads are pending for {names}.")
