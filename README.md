# Coding distillation with GPT-OSS-20B

This report documents a White Circle Halo post-training experiment and was published after the competition cutoff.

The distilled adapter passed 3 of 479 scored SWE-bench Verified trials and 0 of 23 scored Terminal-Bench coding trials. Another 29 trials ended in errors. The expanded run has no matched base evaluation. Secure pass@1 remains unmeasured.

- [Experiment and results](competition/SUBMISSION.md)
- [Submission manifest](competition/submission.yaml)
- [Public GPT-OSS-20B LoRA adapter](https://huggingface.co/talaviyabhavik/halo-gpt-oss-20b-distilled-public/tree/a30e94392c20e716e18a91d515dfc6f98ac277f5)

## Scripts

| Path | Purpose |
| --- | --- |
| [runs/sft](runs/sft) | Modal supervised training, distillation continuation, and both saved Halo recipes |
| [runs/grpo](runs/grpo) | Teacher collection, Daytona grading, reward preparation, and offline GRPO |
| [runs/agent-eval](runs/agent-eval) | Harbor with Daytona, the pinned coding suites, Modal, and Hugging Face Jobs |
| [runs/coding-baseline](runs/coding-baseline) | EvalPlus baseline scripts |
| [runs/vibe-datasets](runs/vibe-datasets) and [tools](tools) | Dataset preparation and validation utilities |

The [manifest](competition/submission.yaml) records the benchmark settings and an example for running evaluation against a separately served model endpoint. Use the public adapter with the pinned base model. The original Modal and HF Jobs scripts use staged private artifacts. Retraining requires the private data paths in the saved recipes. The publication excludes the exact training data and held-out graders.
