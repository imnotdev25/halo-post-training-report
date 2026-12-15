"""Check how the pinned gpt-oss chat template renders assistant messages, to guide answer extraction.

Usage: python3 runs/coding-baseline/template_probe.py
"""
from transformers import AutoTokenizer

REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", revision=REVISION)
prompt = [{"role": "user", "content": "Write a function."}]
for label, message in (
    ("final only", {"role": "assistant", "content": "def f(): pass"}),
    ("thinking + final", {"role": "assistant", "thinking": "plan", "content": "def f(): pass"}),
):
    text = tok.apply_chat_template(prompt + [message], tokenize=False, add_generation_prompt=False)
    print(f"--- {label}")
    print(repr(text[text.index("assistant") - 12:]))
ids = list(tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True))
print("--- generation prompt tail:", repr(tok.decode(ids[-8:])))
for special in ("<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|return|>", "analysis", "final", "assistant"):
    print(special, tok.encode(special, add_special_tokens=False))
