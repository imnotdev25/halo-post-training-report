"""Authenticated, temporary OpenAI-compatible gateway for a single checkpoint."""

import hmac
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

ENGINE_PORT = 8001
TUNNEL_PORT = 8000
ENGINE_URL = f"http://127.0.0.1:{ENGINE_PORT}"
LOCAL_GATEWAY_URL = f"http://127.0.0.1:{TUNNEL_PORT}/v1"
MAX_MODEL_LEN = 131_072
MAX_NUM_SEQS = 16
TERMINUS_EFFORT = "medium"
TERMINUS_TEMPERATURE = 0.2
HARMONY_HEADER_ERROR = b"unexpected tokens remaining in message header"
TERMINUS_ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "plan": {"type": "string"},
        "commands": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"keystrokes": {"type": "string"}, "duration": {"type": "number"}},
                "required": ["keystrokes", "duration"],
                "additionalProperties": False,
            },
        },
        "task_complete": {"type": "boolean"},
    },
    "required": ["analysis", "plan", "commands", "task_complete"],
    "additionalProperties": False,
}


class ModelOutputFormatError(RuntimeError):
    """The engine completed the request but the model reply failed format validation."""


def engine_command(release, max_num_seqs=MAX_NUM_SEQS, documentation_tools=False):
    adapter = release["adapter"]
    base_alias = "halo-base-weights" if adapter else release["model"]
    command = [
        "vllm", "serve", release["snapshot"], "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
        "--served-model-name", base_alias, "--load-format", "runai_streamer", "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.96", "--max-num-seqs", str(max_num_seqs), "--max-num-batched-tokens", "16384",
        "--generation-config", "vllm", "--reasoning-parser", "openai_gptoss",
    ]
    if documentation_tools:
        command += ["--enable-auto-tool-choice", "--tool-call-parser", "openai"]
    if adapter:
        from sft_adapter import fingerprints

        if fingerprints(Path(adapter["path"])) != adapter["files_sha256"]:
            raise ValueError("The adapter changed after CPU staging")
        command += ["--enable-lora", "--max-lora-rank", "8",
                    "--lora-modules", f"{release['model']}={adapter['path']}"]
    return command


def wait_for_engine(process, timeout=600):
    until = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < until:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM stopped during startup with exit code {process.returncode}")
        try:
            with opener.open(f"{ENGINE_URL}/health", timeout=2):
                return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    raise TimeoutError("vLLM did not become healthy within ten minutes")


def check_command_output(model):
    completed = {"analysis": "Ready.", "plan": "No commands needed.", "commands": [], "task_complete": True}
    prompt = "Return a completed turn with an empty commands array. No terminal actions are needed."
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(completed)},
            {"role": "user", "content": "Confirm again. " + prompt},
        ],
        "max_completion_tokens": 1024,
        "reasoning_effort": TERMINUS_EFFORT,
        "temperature": TERMINUS_TEMPERATURE,
        "seed": 17,
        "structured_outputs": {"json": TERMINUS_ACTION_SCHEMA},
    }
    request = urllib.request.Request(f"{ENGINE_URL}/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=60) as response:
            choice = json.load(response)["choices"][0]
        action = json.loads(choice["message"]["content"])
    except urllib.error.HTTPError as exc:
        detail = exc.read(1000)
        if exc.code == 400 and HARMONY_HEADER_ERROR in detail:
            raise ModelOutputFormatError("The model emitted a malformed Harmony header") from exc
        raise RuntimeError(f"vLLM rejected the structured command check ({exc.code})") from exc
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ModelOutputFormatError("The model returned an incomplete or unreadable structured command response") from exc
    if (not isinstance(action, dict) or action.keys() != completed.keys()
            or not isinstance(action["analysis"], str) or not isinstance(action["plan"], str)
            or action["commands"] != [] or action["task_complete"] is not True):
        raise ModelOutputFormatError("The model returned an unexpected structured command")
    print("vLLM structured command check passed.", flush=True)


def stop_engine(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextmanager
def running_gateway(release, token, host):
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(gateway(release, token), host=host, port=TUNNEL_PORT,
                                          access_log=False, log_level="warning"))
    worker = Thread(target=server.run, daemon=True)
    worker.start()
    try:
        until = time.monotonic() + 15
        while not server.started and worker.is_alive() and time.monotonic() < until:
            time.sleep(0.1)
        if not server.started:
            raise RuntimeError("The evaluation gateway failed to start")
        yield
    finally:
        server.should_exit = True
        worker.join(timeout=2)


def public_metadata(release):
    keys = ("stage", "checkpoint", "repo_id", "model", "run_id", "subfolder")
    return {key: release[key] for key in keys if key in release}


def gateway(release, token):
    import httpx
    from fastapi import Depends, FastAPI, HTTPException, Request, Response
    from fastapi.responses import JSONResponse

    def authorize(request: Request):
        expected = f"Bearer {token}".encode()
        if not hmac.compare_digest(request.headers.get("authorization", "").encode(), expected):
            raise HTTPException(status_code=401, detail="Authorization required")

    api = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, dependencies=[Depends(authorize)])

    @api.get("/v1/halo/checkpoint")
    def checkpoint():
        return public_metadata(release)

    @api.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": release["model"], "object": "model", "owned_by": "halo"}]}

    @api.post("/v1/chat/completions")
    async def complete(request: Request):
        try:
            payload = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Expected a JSON chat request") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Expected a JSON object")
        if payload.get("model") != release["model"]:
            raise HTTPException(status_code=404, detail="Model does not match the selected checkpoint")
        if payload.get("stream"):
            raise HTTPException(status_code=400, detail="This evaluation endpoint accepts non-streaming chat")
        try:
            async with httpx.AsyncClient(base_url=ENGINE_URL, timeout=180, trust_env=False) as client:
                upstream = await client.post("/v1/chat/completions", json=payload)
        except httpx.RequestError as exc:
            raise HTTPException(status_code=503, detail="The inference engine is unavailable") from exc
        output_format = payload.get("structured_outputs")
        if (upstream.status_code == 400 and HARMONY_HEADER_ERROR in upstream.content
                and isinstance(output_format, dict) and output_format.get("json") == TERMINUS_ACTION_SCHEMA):
            print("Model emitted a malformed Harmony header. Harbor will receive a parse failure.", flush=True)
            return JSONResponse({
                "id": "chatcmpl-invalid-model-reply",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": release["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Invalid model reply."},
                             "finish_reason": "stop"}],
            })
        if (upstream.status_code == 400 and payload.get("max_completion_tokens") is None
                and payload.get("max_tokens") is None
                and re.search(rb"max_tokens must be at least 1, got (?:0|-\d+)\.", upstream.content)):
            # vLLM can report an exhausted context as a nonpositive sampling budget.
            return JSONResponse({"error": {
                "message": f"Prompt exceeded the maximum context length of {MAX_MODEL_LEN} tokens including the response.",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            }}, status_code=400)
        return Response(upstream.content, status_code=upstream.status_code, media_type="application/json")

    return api
