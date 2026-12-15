"""Generate final Python demonstrations via Bedrock or the configured teacher gateway."""

import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from rewards import NoJudgeRedirects

MODEL = "global.amazon.ergo-1.0"
ENDPOINT = "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
REASONING_EFFORT = "medium"
MAX_TOKENS = 8192


def ask_ergo(prompt):
    token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    if not token:
        raise ValueError("Direct Bedrock teacher calls require AWS_BEARER_TOKEN_BEDROCK in halo-secret")
    return request_answer(prompt, MODEL, ENDPOINT, token,
                          reasoning_effort=REASONING_EFFORT)


def ask_gateway_teacher(prompt, model):
    base = os.environ["JUDGE_BASE_URL"].rstrip("/")
    url = urlsplit(base)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Set JUDGE_BASE_URL to an HTTPS OpenAI-compatible base URL")
    return request_answer(prompt, model, f"{base}/chat/completions", os.environ["JUDGE_API_KEY"])


def request_answer(prompt, model, endpoint, api_key, **options):
    request = urllib.request.Request(
        endpoint,
        json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": "Return only a complete Python solution defining solve(value)."},
                {"role": "user", "content": prompt},
            ],
            "max_completion_tokens": MAX_TOKENS,
            **options,
        }).encode(),
        {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.build_opener(NoJudgeRedirects()).open(request, timeout=120) as response:
            result = json.load(response)
        choice = result["choices"][0]
        code = choice["message"]["content"]
        usage = {key: (result.get("usage") or {}).get(key) for key in ("prompt_tokens", "completion_tokens")}
        return {"answer": code if choice["finish_reason"] == "stop" and isinstance(code, str) else "",
                "finish_reason": choice["finish_reason"], "usage": usage, "reported_model": result.get("model")}
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Teacher {model} request failed with HTTP {exc.code}") from None
    except (ValueError, TypeError, KeyError, IndexError, urllib.error.URLError, TimeoutError):
        raise RuntimeError(f"Teacher {model} connection or response failed") from None
