"""Answer extraction for gpt-oss harmony output, shared by the baseline and GRPO launchers.

Usage: python3 runs/coding-baseline/extract.py  (runs the self-test)
"""
import re

FINAL = "<|channel|>final<|message|>"
ANALYSIS = "<|channel|>analysis<|message|>"
COMMENTARY = "<|channel|>commentary<|message|>"
START_ASSISTANT = "<|start|>assistant"
END = "<|end|>"
RETURN = "<|return|>"
CALL = "<|call|>"
FENCE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)


def final_text(raw):
    """Return the text of the last final-channel message, or '' when the model never reached one."""
    text = raw.removesuffix(RETURN).split(CALL, 1)[0]
    if FINAL in text:
        return text.rsplit(FINAL, 1)[1].strip()
    # No final channel: a truncated or off-template answer. Tool calls and commentary are not answers.
    for channel in (COMMENTARY, CALL):
        if channel in text:
            text = text.split(channel, 1)[0]
    if ANALYSIS in text:
        return ""
    return text.split(START_ASSISTANT, 1)[-1].strip()


def extract_code(raw):
    """Return the candidate Python source from a harmony completion, or '' when there is none."""
    answer = final_text(raw)
    if not answer:
        return ""
    stripped = answer.strip()
    fence = FENCE.fullmatch(stripped)
    if fence:
        return fence[1]
    blocks = FENCE.findall(stripped)
    if blocks:
        return max(blocks, key=len)
    return stripped


if __name__ == "__main__":
    cases = {
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>```python\nx=1\n```<|return|>": "x=1",
        "<|channel|>final<|message|>```python\nx=2\n```<|return|>": "x=2",
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>def f(): pass<|return|>": "def f(): pass",
        "<|channel|>analysis<|message|>think think<|end|>": "",
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>commentary<|message|>note<|end|><|start|>assistant<|channel|>final<|message|>```python\ny=3\n```<|return|>": "y=3",
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>Here you go:\n```python\nz=4\n```\nDone.<|return|>": "z=4",
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>def a(): pass<|call|>": "def a(): pass",
    }
    for raw, expected in cases.items():
        got = extract_code(raw)
        assert got == expected, (raw, got, expected)
    print(f"extract.py self-test passed ({len(cases)} cases)")
