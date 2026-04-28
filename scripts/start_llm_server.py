"""
LLM Server — OpenAI-compatible API backed by Ollama or llama.cpp
Usage:
    python serve.py [--backend ollama|llamacpp] [--host 0.0.0.0] [--port 8000]

Endpoints:
    GET  /health
    GET  /v1/models
    POST /v1/chat/completions   (streaming + non-streaming)
    POST /v1/completions        (streaming + non-streaming)
"""

import argparse
import asyncio
import atexit
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from typing import AsyncIterator, Literal, Optional
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from llm_serving.llama_cpp_wrapper import LlamaCppWrapper

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODELS_DIR = os.getenv("OLLAMA_MODELS", "/mnt/d/models")
LLAMACPP_BASE_URL = os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:0.8b")

# Set at startup via CLI arg
BACKEND: Literal["ollama", "llamacpp", "llamacpp-local"] = "ollama"

# Populated when backend == "llamacpp-local"
_LOCAL_LLM: LlamaCppWrapper | None = None

# Populated when --start-backend is used
_BACKEND_PROC: subprocess.Popen | None = None

# ---------------------------------------------------------------------------
# Pydantic schemas (OpenAI-compatible)
# ---------------------------------------------------------------------------


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = DEFAULT_MODEL
    messages: list[Message]
    stream: bool = False
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stop: Optional[str | list[str]] = None
    seed: Optional[int] = None


class CompletionRequest(BaseModel):
    model: str = DEFAULT_MODEL
    prompt: str
    stream: bool = False
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stop: Optional[str | list[str]] = None
    seed: Optional[int] = None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="LLM Server", version="1.0.0")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    proc_status: str | None = None
    if _BACKEND_PROC is not None:
        rc = _BACKEND_PROC.poll()
        proc_status = "running" if rc is None else f"exited({rc})"

    if BACKEND == "llamacpp-local":
        return {"status": "ok", "backend": BACKEND, "process": proc_status}

    backend_url = _backend_url()
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{backend_url}/")
            return {"status": "ok", "backend": BACKEND, "backend_status": r.status_code, "process": proc_status}
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "backend": BACKEND, "detail": str(exc), "process": proc_status},
        )


# ---------------------------------------------------------------------------
# Models list
# ---------------------------------------------------------------------------


@app.get("/v1/models")
async def list_models():
    if BACKEND == "ollama":
        return await _ollama_list_models()
    return await _llamacpp_list_models()


async def _ollama_list_models():
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            r.raise_for_status()
            data = r.json()
            models = [
                {
                    "id": m["name"],
                    "object": "model",
                    "created": int(m.get("modified_at", "0").split("T")[0].replace("-", "") or 0),
                    "owned_by": "ollama",
                }
                for m in data.get("models", [])
            ]
            return {"object": "list", "data": models}
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Ollama error: {exc}")


async def _llamacpp_list_models():
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            r = await client.get(f"{LLAMACPP_BASE_URL}/v1/models")
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"llama.cpp error: {exc}")


# ---------------------------------------------------------------------------
# Chat completions
# ---------------------------------------------------------------------------


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    if BACKEND == "ollama":
        return await _ollama_chat(req)
    if BACKEND == "llamacpp-local":
        return await _local_chat(req)
    return await _llamacpp_chat(req)


# --- Ollama chat ---


async def _ollama_chat(req: ChatCompletionRequest):
    payload = {
        "model": req.model,
        "messages": [m.model_dump() for m in req.messages],
        "stream": req.stream,
        "options": _ollama_options(req),
    }

    if req.stream:
        return StreamingResponse(
            _ollama_chat_stream(payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async with httpx.AsyncClient(timeout=300) as client:
        try:
            r = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

    data = r.json()
    return _ollama_chat_to_openai(data, req.model, stream=False)


async def _ollama_chat_stream(payload: dict) -> AsyncIterator[str]:
    comp_id = f"chatcmpl-{uuid.uuid4().hex}"
    model = payload["model"]
    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                delta_content = chunk.get("message", {}).get("content", "")
                finish_reason = "stop" if chunk.get("done") else None

                sse_data = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": delta_content} if delta_content else {},
                            "finish_reason": finish_reason,
                        }
                    ],
                }
                yield f"data: {json.dumps(sse_data)}\n\n"

                if chunk.get("done"):
                    break

    yield "data: [DONE]\n\n"


def _ollama_chat_to_openai(data: dict, model: str, stream: bool) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": data.get("message", {"role": "assistant", "content": ""}),
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        },
    }


# --- llama.cpp-local chat (in-process inference via llama-cpp-python) ---


async def _local_chat(req: ChatCompletionRequest):
    assert _LOCAL_LLM is not None
    messages = [m.model_dump() for m in req.messages]
    kwargs = dict(
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        stop=req.stop,
        seed=req.seed,
    )
    if req.stream:
        return StreamingResponse(
            _LOCAL_LLM.chat_complete_stream(messages, **kwargs),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, lambda: _LOCAL_LLM.chat_complete(messages, **kwargs))
    return result


# --- llama.cpp chat (proxies to llama.cpp server's OpenAI-compatible endpoint) ---


async def _llamacpp_chat(req: ChatCompletionRequest):
    payload = req.model_dump(exclude_none=True)

    if req.stream:
        return StreamingResponse(
            _llamacpp_proxy_stream(f"{LLAMACPP_BASE_URL}/v1/chat/completions", payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async with httpx.AsyncClient(timeout=300) as client:
        try:
            r = await client.post(f"{LLAMACPP_BASE_URL}/v1/chat/completions", json=payload)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc))


# ---------------------------------------------------------------------------
# Text completions
# ---------------------------------------------------------------------------


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    if BACKEND == "ollama":
        return await _ollama_completion(req)
    if BACKEND == "llamacpp-local":
        return await _local_completion(req)
    return await _llamacpp_completion(req)


async def _local_completion(req: CompletionRequest):
    assert _LOCAL_LLM is not None
    kwargs = dict(
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        stop=req.stop,
        seed=req.seed,
    )
    if req.stream:
        return StreamingResponse(
            _LOCAL_LLM.complete_stream(req.prompt, **kwargs),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, lambda: _LOCAL_LLM.complete(req.prompt, **kwargs))
    return result


async def _ollama_completion(req: CompletionRequest):
    payload = {
        "model": req.model,
        "prompt": req.prompt,
        "stream": req.stream,
        "options": _ollama_options(req),
    }

    if req.stream:
        return StreamingResponse(
            _ollama_completion_stream(payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async with httpx.AsyncClient(timeout=300) as client:
        try:
            r = await client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

    data = r.json()
    return {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{"text": data.get("response", ""), "index": 0, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        },
    }


async def _ollama_completion_stream(payload: dict) -> AsyncIterator[str]:
    comp_id = f"cmpl-{uuid.uuid4().hex}"
    model = payload["model"]
    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/generate", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                sse_data = {
                    "id": comp_id,
                    "object": "text_completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "text": chunk.get("response", ""),
                            "finish_reason": "stop" if chunk.get("done") else None,
                        }
                    ],
                }
                yield f"data: {json.dumps(sse_data)}\n\n"

                if chunk.get("done"):
                    break

    yield "data: [DONE]\n\n"


async def _llamacpp_completion(req: CompletionRequest):
    payload = req.model_dump(exclude_none=True)

    if req.stream:
        return StreamingResponse(
            _llamacpp_proxy_stream(f"{LLAMACPP_BASE_URL}/v1/completions", payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async with httpx.AsyncClient(timeout=300) as client:
        try:
            r = await client.post(f"{LLAMACPP_BASE_URL}/v1/completions", json=payload)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _backend_url() -> str:
    if BACKEND == "ollama":
        return OLLAMA_BASE_URL
    if BACKEND == "llamacpp-local":
        return "(in-process)"
    return LLAMACPP_BASE_URL


def _ollama_options(req) -> dict:
    opts = {}
    if req.temperature is not None:
        opts["temperature"] = req.temperature
    if req.top_p is not None:
        opts["top_p"] = req.top_p
    if req.max_tokens is not None:
        opts["num_predict"] = req.max_tokens
    if req.seed is not None:
        opts["seed"] = req.seed
    if req.stop is not None:
        opts["stop"] = req.stop if isinstance(req.stop, list) else [req.stop]
    return opts


async def _llamacpp_proxy_stream(url: str, payload: dict) -> AsyncIterator[str]:
    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line:
                    yield f"{line}\n\n"
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Backend process management
# ---------------------------------------------------------------------------


def _find_llamacpp_bin(hint: str | None = None) -> str:
    """Locate the llama-server binary, or raise FileNotFoundError."""
    if hint:
        if os.path.isfile(hint):
            return hint
        raise FileNotFoundError(f"llama-server binary not found at: {hint}")

    found = shutil.which("llama-server")
    if found:
        return found

    # Common build locations relative to cwd
    candidates = [
        r".\llama-server.exe",
        r".\build\bin\llama-server.exe",
        r".\llama.cpp\build\bin\llama-server.exe",
        r".\build\bin\llama-server",
        r".\llama.cpp\build\bin\llama-server",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)

    raise FileNotFoundError(
        "llama-server binary not found. "
        "Download a release from https://github.com/ggml-org/llama.cpp/releases "
        "or pass --llamacpp-bin /path/to/llama-server"
    )


def _launch_ollama(ollama_bin: str = "ollama") -> subprocess.Popen:
    """Start `ollama serve` as a managed subprocess."""
    bin_path = shutil.which(ollama_bin) or ollama_bin
    print(f"Starting Ollama: {bin_path} serve")
    proc = subprocess.Popen([bin_path, "serve"], stdout=sys.stdout, stderr=sys.stderr)
    return proc


def _launch_llamacpp_server(
    bin_path: str,
    model_path: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    n_ctx: int = 4096,
    n_gpu_layers: int = 0,
    threads: int = 0,
    parallel: int = 1,
    alias: str = "",
) -> subprocess.Popen:
    """Start llama-server as a managed subprocess."""
    resolved_alias = alias or os.path.splitext(os.path.basename(model_path))[0]
    cmd = [
        bin_path,
        "--model", model_path,
        "--host", host,
        "--port", str(port),
        "--ctx-size", str(n_ctx),
        "--n-gpu-layers", str(n_gpu_layers),
        "--parallel", str(parallel),
        "--alias", resolved_alias,
    ]
    if threads > 0:
        cmd += ["--threads", str(threads)]
    print(f"Starting llama-server:")
    print(f"  Binary  : {bin_path}")
    print(f"  Model   : {model_path}")
    print(f"  Address : http://{host}:{port}")
    print(f"  Context : {n_ctx} tokens  GPU layers: {n_gpu_layers}")
    proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    return proc


def _wait_for_backend_ready(url: str, timeout: int = 60) -> None:
    """Poll *url* until it returns a non-5xx response or *timeout* seconds pass."""
    print(f"Waiting for backend at {url} (up to {timeout}s)...")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # If we launched the process, check it hasn't died immediately
        if _BACKEND_PROC is not None and _BACKEND_PROC.poll() is not None:
            raise RuntimeError(f"Backend process exited with code {_BACKEND_PROC.returncode}")
        try:
            import httpx as _httpx
            with _httpx.Client(timeout=3) as client:
                r = client.get(url)
                if r.status_code < 500:
                    print("Backend is ready.")
                    return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(f"Backend at {url} did not become ready within {timeout}s")


def _stop_backend_proc() -> None:
    """Terminate the managed backend subprocess (registered with atexit)."""
    global _BACKEND_PROC
    if _BACKEND_PROC is not None and _BACKEND_PROC.poll() is None:
        print("Stopping backend process...")
        _BACKEND_PROC.terminate()
        try:
            _BACKEND_PROC.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _BACKEND_PROC.kill()


atexit.register(_stop_backend_proc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM API server (Ollama / llama.cpp backend)")
    parser.add_argument(
        "--backend",
        choices=["ollama", "llamacpp", "llamacpp-local"],
        default="ollama",
        help="Backend to use (default: ollama)",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to a GGUF model file (required for llamacpp-local; also used to launch llamacpp server)",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=4096,
        help="Context window size in tokens (default: 4096)",
    )
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=0,
        help="GPU layers to offload (default: 0 = CPU)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host for this API server (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for this API server (default: 8000)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Default model (default: {DEFAULT_MODEL})")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")

    # Backend process management
    parser.add_argument(
        "--start-backend",
        action="store_true",
        help="Launch the backend process (ollama serve or llama-server) automatically",
    )
    parser.add_argument(
        "--ollama-bin",
        default="ollama",
        metavar="PATH",
        help="Path to the ollama binary (default: ollama, resolved via PATH)",
    )
    parser.add_argument(
        "--llamacpp-bin",
        default=None,
        metavar="PATH",
        help="Path to the llama-server binary (auto-detected if not set)",
    )
    parser.add_argument(
        "--llamacpp-threads",
        type=int,
        default=0,
        help="CPU threads for llama-server (0 = auto, default: 0)",
    )
    parser.add_argument(
        "--llamacpp-parallel",
        type=int,
        default=1,
        help="Parallel request slots for llama-server (default: 1)",
    )
    parser.add_argument(
        "--llamacpp-alias",
        default="",
        metavar="ALIAS",
        help="Model alias shown in /v1/models (default: derived from filename)",
    )
    parser.add_argument(
        "--ready-timeout",
        type=int,
        default=60,
        metavar="SECONDS",
        help="Seconds to wait for the backend to become ready (default: 60)",
    )

    args = parser.parse_args()

    BACKEND = args.backend
    DEFAULT_MODEL = args.model

    if BACKEND == "llamacpp-local":
        if not args.model_path:
            parser.error("--model-path is required when using the llamacpp-local backend")
        print(f"Loading GGUF model: {args.model_path}")
        _LOCAL_LLM = LlamaCppWrapper(
            model_path=args.model_path,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
        )

    if args.start_backend:
        if BACKEND == "ollama":
            _BACKEND_PROC = _launch_ollama(args.ollama_bin)
            _wait_for_backend_ready(f"{OLLAMA_BASE_URL}/", timeout=args.ready_timeout)

        elif BACKEND == "llamacpp":
            if not args.model_path:
                parser.error("--model-path is required when using --start-backend with llamacpp")
            bin_path = _find_llamacpp_bin(args.llamacpp_bin)
            parsed_url = urlparse(LLAMACPP_BASE_URL)
            ll_host = parsed_url.hostname or "127.0.0.1"
            ll_port = parsed_url.port or 8080
            _BACKEND_PROC = _launch_llamacpp_server(
                bin_path=bin_path,
                model_path=args.model_path,
                host=ll_host,
                port=ll_port,
                n_ctx=args.n_ctx,
                n_gpu_layers=args.n_gpu_layers,
                threads=args.llamacpp_threads,
                parallel=args.llamacpp_parallel,
                alias=args.llamacpp_alias,
            )
            _wait_for_backend_ready(f"{LLAMACPP_BASE_URL}/health", timeout=args.ready_timeout)

        elif BACKEND == "llamacpp-local":
            pass  # in-process, no subprocess needed

    print(f"Starting LLM server on http://{args.host}:{args.port}")
    print(f"  Backend : {BACKEND}")
    print(f"  Model   : {DEFAULT_MODEL}")
    if BACKEND == "ollama":
        print(f"  Ollama  : {OLLAMA_BASE_URL}")
        print(f"  Models  : {OLLAMA_MODELS_DIR}")
    elif BACKEND == "llamacpp-local":
        print(f"  Model path : {args.model_path}")
        print(f"  n_ctx      : {args.n_ctx}")
        print(f"  GPU layers : {args.n_gpu_layers}")
    else:
        print(f"  llama.cpp: {LLAMACPP_BASE_URL}")

    uvicorn.run(
        "serve:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
