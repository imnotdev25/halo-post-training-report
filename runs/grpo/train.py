"""One-H200 Halo coding GRPO. Invoked by torchrun in the Halo image."""
import json
import math
import os
from pathlib import Path
import time

import torch
from transformers import TrainerCallback
from transformers.trainer import DEFAULT_CALLBACKS
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo import offline


class HalfHourCheckpoint(TrainerCallback):
    def on_train_begin(self, args, state, control, model, **kwargs):
        self.started = time.monotonic()
        self.next_save = self.started + 1800
        self.initial = {name: param.detach().cpu().clone() for name, param in model.named_parameters()
                        if param.requires_grad}
        if not self.initial:
            raise RuntimeError("No trainable parameters")
        torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, args, state, control, **kwargs):
        now = time.monotonic()
        if now >= self.next_save or state.global_step == state.max_steps:
            control.should_save = True
            while self.next_save <= now:
                self.next_save += 1800
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs and not math.isfinite(logs["loss"]):
            raise FloatingPointError("Nonfinite training loss")
        metrics_path = os.environ.get("HALO_METRICS_PATH")
        if logs and metrics_path and state.is_world_process_zero:
            metrics = {key: value for key, value in logs.items()
                       if isinstance(value, (int, float)) and math.isfinite(value)}
            row = {"step": state.global_step, "elapsed_seconds": time.monotonic() - self.started,
                   "metrics": metrics}
            with Path(metrics_path).open("a", encoding="utf-8") as output:
                output.write(json.dumps(row, allow_nan=False) + "\n")

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not (checkpoint / "trainer_state.json").is_file():
            raise RuntimeError(f"Incomplete checkpoint at step {state.global_step}")
        print(f"COMMIT_HALO_CHECKPOINT {state.global_step}", flush=True)

    def on_train_end(self, args, state, control, model, processing_class, **kwargs):
        if state.global_step != state.max_steps:
            raise RuntimeError("Training ended before the requested step count")
        params = dict(model.named_parameters())
        changed = False
        for name, initial in self.initial.items():
            final = params[name].detach().cpu()
            if not torch.isfinite(final).all():
                raise FloatingPointError(f"Nonfinite adapter tensor {name}")
            changed |= not torch.equal(initial, final)
        if not changed:
            raise RuntimeError("Adapter weights did not change")
        destination = Path(os.environ["HALO_ADAPTER_DIR"])
        model.save_pretrained(destination)
        processing_class.save_pretrained(destination)
        if not (destination / "adapter_config.json").exists():
            raise RuntimeError("PEFT adapter export missing")
        (destination / "training_summary.json").write_text(json.dumps({
            "steps": state.global_step, "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
            "adapter_changed": changed,
        }))


if __name__ == "__main__":
    if os.environ.get("HALO_SFT_ADAPTER"):
        from peft_warm_start import SFTWarmStart

        DEFAULT_CALLBACKS.append(SFTWarmStart)
    DEFAULT_CALLBACKS.append(HalfHourCheckpoint)
    with_distributed_teardown(offline.main)()
