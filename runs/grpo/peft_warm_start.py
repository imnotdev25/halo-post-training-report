"""Initialize the trainable single-GPU LoRA from a verified earlier adapter."""

import json
import os
from pathlib import Path

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import TrainerCallback

from sft_adapter import fingerprints


class SFTWarmStart(TrainerCallback):
    def on_train_begin(self, args, state, control, model, **kwargs):
        adapter = Path(os.environ["HALO_SFT_ADAPTER"])
        if fingerprints(adapter) != json.loads(os.environ["HALO_SFT_ADAPTER_SHA256"]):
            raise ValueError("SFT adapter changed since rollout generation")
        weights = load_file(adapter / "adapter_model.safetensors")
        current = get_peft_model_state_dict(model, save_embedding_layers=False)
        if weights.keys() != current.keys() or any(weights[key].shape != current[key].shape for key in weights):
            raise ValueError("SFT adapter tensors do not match the trainable policy's LoRA layers")
        for value in weights.values():
            if not torch.isfinite(value).all():
                raise FloatingPointError("SFT adapter contains nonfinite weights")
        result = set_peft_model_state_dict(model, weights, adapter_name="default")
        if result.unexpected_keys:
            raise ValueError(f"Unexpected adapter keys: {result.unexpected_keys}")
        loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
        if any(not torch.equal(value.detach().cpu(), weights[key].to(dtype=value.dtype))
               for key, value in loaded.items()):
            raise RuntimeError("The training policy failed to load the exact SFT adapter")
        print("Loaded and verified the SFT LoRA before the first optimizer step", flush=True)
