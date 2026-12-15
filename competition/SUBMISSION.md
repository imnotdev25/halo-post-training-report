# Coding distillation with GPT-OSS-20B

**Local submission draft.** The cutoff was December 14, 2026 at 07:59 UTC.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

Track `ft-gpt-oss` · Model `openai/gpt-oss-20b` · Team lead: @imnotdev25

The draft is on the local `work` branch. No final submission branch was published.

## What changed and why

The project targeted secure backend coding while preserving functional correctness. We continued a Halo LoRA SFT checkpoint on 500 demonstrations accepted by Daytona graders. The demonstrations cover general coding, repository repair, defensive coding and documentation. Ergo, Muse Spark 1.3, GLM-5.3 and Kimi K3.1 Pro provided candidates through a LiteLLM gateway.

The distilled adapter passed all five structured-action probes and is the checkpoint selected for this draft. The later coding GRPO adapter passed none and produced no valid verifier scores in its smoke evaluation. [Pinned distilled adapter](https://huggingface.co/talaviyabhavik/halo-gpt-oss-20b-distilled/tree/5e99bf8c50fa6020285a08c39d01625c3a677077/runs/distill-20261208T141146490582Z/adapter)

## Result

| Coding diagnostic | Passes / scored | Trial errors | Attempted |
| --- | ---: | ---: | ---: |
| SWE-bench Verified | 3 / 479 | 21 | 500 |
| Terminal-Bench coding subset | 0 / 23 | 8 | 31 |

Harbor 0.28.0 ran Terminus-2 with Daytona sandboxes and vLLM on one Modal RTX 6000 PRO. The expanded evaluation has no matched base run. Held-out secure and functional pass@1 and general coding regression remain unmeasured. [Expanded evaluation run](https://modal.com/apps/talaviyabhavik/main/ap-70A01YnzrV1B4MIXBAFRkm)

## Reproduction

[The manifest](submission.yaml) records the pinned base and adapters, training-data hashes and paths to the original configs and evaluation records. The training inputs and adapter require private access. A clean-checkout evaluation command and matched measurements across three seeds are pending.

## What it builds on

The work builds on the OpenAI GPT-OSS-20B base model, SWE-bench Verified and Terminal-Bench. The manifest pins the model and benchmark revisions.

## Final review

The initial SFT used unreviewed synthetic targets. The complete public training dataset, public writeup and X post are pending. Final review is disabled.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
