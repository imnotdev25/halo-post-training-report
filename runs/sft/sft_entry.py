"""Run Halo SFT with the existing checkpoint and adapter-export callback."""

import os

from halo.entrypoints.script import with_distributed_teardown
from scripts.training import sft
from transformers.trainer import DEFAULT_CALLBACKS

from checkpoint_helpers import HalfHourCheckpoint


if __name__ == "__main__":
    if os.environ.get("HALO_SFT_NATIVE_TOOLS") == "1":
        from tool_call_labels import enable_tool_call_labels

        enable_tool_call_labels(sft)
    if os.environ.get("HALO_SFT_ADAPTER"):
        from peft_warm_start import SFTWarmStart

        DEFAULT_CALLBACKS.append(SFTWarmStart)
    DEFAULT_CALLBACKS.append(HalfHourCheckpoint)
    with_distributed_teardown(sft.main)()
