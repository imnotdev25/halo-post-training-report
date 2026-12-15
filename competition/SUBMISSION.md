# Coding distillation with GPT-OSS-20B

**Post-competition report.** The cutoff was December 14, 2026 at 07:59 UTC.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

Track `ft-gpt-oss` · Model `openai/gpt-oss-20b` · Team lead: @imnotdev25

The competition record is on the local `work` branch. The report and scripts are public in a standalone repository.

## What changed and why

The project targeted secure backend coding while preserving functional correctness. We continued a Halo LoRA SFT checkpoint on 500 demonstrations accepted by Daytona graders. The demonstrations cover general coding, repository repair, defensive coding and documentation. Ergo, Muse Spark 1.3, GLM-5.3 and Kimi K3.1 Pro provided candidates through a LiteLLM gateway.

The distilled adapter passed all five structured-action probes. The later coding GRPO adapter passed none and produced no valid verifier scores in its smoke evaluation. [Public distilled adapter](https://huggingface.co/talaviyabhavik/halo-gpt-oss-20b-distilled-public/tree/a30e94392c20e716e18a91d515dfc6f98ac277f5)

## Result

| Coding diagnostic | Passes / scored | Trial errors | Attempted |
| --- | ---: | ---: | ---: |
| SWE-bench Verified | 3 / 479 | 21 | 500 |
| Terminal-Bench coding subset | 0 / 23 | 8 | 31 |

Harbor 0.28.0 ran Terminus-2 with Daytona sandboxes and vLLM on one Modal RTX 6000 PRO. The expanded evaluation has no matched base run. Held-out secure and functional pass@1 and general coding regression remain unmeasured. [Expanded evaluation run](https://modal.com/apps/talaviyabhavik/main/ap-70A01YnzrV1B4MIXBAFRkm)

## Reproduction

[The manifest](submission.yaml) records the pinned base and adapters, training-data hashes, scripts, and original training recipes. The adapter is public. The exact training inputs and run logs require private access. A clean-checkout competition rerun and matched measurements across three seeds are pending.

## What it builds on

The work builds on White Circle Halo, OpenAI GPT-OSS-20B, SWE-bench Verified and Terminal-Bench. The manifest pins their revisions.

## Final review

The initial SFT used unreviewed synthetic targets. No complete public training dataset or official submission announcement was published. Final review is disabled.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
