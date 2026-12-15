"""Checks for delegate.py and sysdesign_dataset.py. Run: python3 tools/test_tools.py"""
import re

import delegate
import sysdesign_dataset as sd

# Every harness is built read-only, takes the model, and ends with the prompt.
for name in delegate.HARNESSES:
    argv = delegate.build_argv(f"{name}:m1", "do X", "/tmp/last.txt")
    assert argv[-1] == "do X" and "m1" in argv, argv
    assert {"plan", "read-only", "ask", "read_file"} & set(argv), argv
assert delegate.build_argv("vibe:m", "t")[-2:] == ["-p", "t"]
assert delegate.build_argv("codex", "t", "/tmp/x")[-3:] == ["-o", "/tmp/x", "t"]
assert delegate.parse_review("BEST: codex\nVERDICT: FAIL\nrevised:\nBEST: `claude`\nVERDICT: PASS") == ("claude", True)
assert delegate.parse_review("no verdict here") == (None, False)

keep = {s["name"]: s.get("keep") for s in sd.SOURCES}
assert re.search(keep["aosa"], "https://aosabook.org/en/v2/nginx.html")
assert not re.search(keep["aosa"], "https://aosabook.org/en/v2/index.html")
assert re.search(keep["gitlab-design-docs"], sd.GITLAB + "activity_pub")
assert not re.search(keep["gitlab-design-docs"], sd.GITLAB)

src = {"name": "s", "license": "L"}
assert sd.to_row(src, "u", {"metadata": {"statusCode": 404}, "markdown": "x" * 5000}) is None
assert sd.to_row(src, "u", {"metadata": {"statusCode": 200}, "markdown": "short"}) is None
assert sd.to_row(src, "u", {"metadata": {"statusCode": 200, "title": "T"}, "markdown": "x" * 5000})["license"] == "L"
print("ok")
