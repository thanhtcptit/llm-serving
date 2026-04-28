"""
LlamaCppWrapper — in-process GGUF inference via llama-cpp-python.

Usage:
    from llama_cpp_wrapper import LlamaCppWrapper

    llm = LlamaCppWrapper("path/to/model.gguf")

    # Non-streaming chat
    response = llm.chat_complete([{"role": "user", "content": "Hello!"}])

    # Streaming chat
    async for chunk in llm.chat_complete_stream([{"role": "user", "content": "Hello!"}]):
        print(chunk, end="", flush=True)
"""

import asyncio
import json
import time
import uuid
from functools import partial
from typing import AsyncIterator, Iterator

from llama_cpp import Llama


class LlamaCppWrapper:
    """Thin wrapper around llama-cpp-python that exposes OpenAI-compatible output."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = 0,
        n_threads: int | None = None,
        verbose: bool = False,
    ) -> None:
        """
        Args:
            model_path:    Path to a GGUF model file.
            n_ctx:         Context window size in tokens.
            n_gpu_layers:  Number of layers to offload to GPU (0 = CPU only).
            n_threads:     CPU threads to use (None = auto).
            verbose:       Whether to print llama.cpp progress to stdout.
        """
        self._model_path = model_path
        self._model_id = model_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            verbose=verbose,
        )

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    def chat_complete(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = 512,
        stop: str | list[str] | None = None,
        seed: int | None = None,
    ) -> dict:
        """Return an OpenAI-compatible chat completion dict (non-streaming)."""
        kwargs = self._build_kwargs(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            seed=seed,
        )
        result = self._llm.create_chat_completion(messages=messages, stream=False, **kwargs)
        return self._normalise_chat(result)

    async def chat_complete_stream(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = 512,
        stop: str | list[str] | None = None,
        seed: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield OpenAI-compatible SSE strings for a streaming chat completion."""
        kwargs = self._build_kwargs(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            seed=seed,
        )
        comp_id = f"chatcmpl-{uuid.uuid4().hex}"
        loop = asyncio.get_event_loop()

        fn = partial(
            self._llm.create_chat_completion,
            messages=messages,
            stream=True,
            **kwargs,
        )
        iterator: Iterator = await loop.run_in_executor(None, fn)

        for chunk in iterator:
            choice = chunk["choices"][0]
            delta = choice.get("delta", {})
            finish_reason = choice.get("finish_reason")
            sse = {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": self._model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            yield f"data: {json.dumps(sse)}\n\n"

        yield "data: [DONE]\n\n"

    # ------------------------------------------------------------------
    # Text completions
    # ------------------------------------------------------------------

    def complete(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = 512,
        stop: str | list[str] | None = None,
        seed: int | None = None,
    ) -> dict:
        """Return an OpenAI-compatible text completion dict (non-streaming)."""
        kwargs = self._build_kwargs(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            seed=seed,
        )
        result = self._llm.create_completion(prompt=prompt, stream=False, **kwargs)
        return self._normalise_completion(result)

    async def complete_stream(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = 512,
        stop: str | list[str] | None = None,
        seed: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield OpenAI-compatible SSE strings for a streaming text completion."""
        kwargs = self._build_kwargs(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            seed=seed,
        )
        comp_id = f"cmpl-{uuid.uuid4().hex}"
        loop = asyncio.get_event_loop()

        fn = partial(
            self._llm.create_completion,
            prompt=prompt,
            stream=True,
            **kwargs,
        )
        iterator: Iterator = await loop.run_in_executor(None, fn)

        for chunk in iterator:
            choice = chunk["choices"][0]
            sse = {
                "id": comp_id,
                "object": "text_completion.chunk",
                "created": int(time.time()),
                "model": self._model_id,
                "choices": [
                    {
                        "index": 0,
                        "text": choice.get("text", ""),
                        "finish_reason": choice.get("finish_reason"),
                    }
                ],
            }
            yield f"data: {json.dumps(sse)}\n\n"

        yield "data: [DONE]\n\n"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_kwargs(
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
        stop: str | list[str] | None,
        seed: int | None,
    ) -> dict:
        kwargs: dict = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if stop is not None:
            kwargs["stop"] = stop if isinstance(stop, list) else [stop]
        if seed is not None:
            kwargs["seed"] = seed
        return kwargs

    def _normalise_chat(self, result: dict) -> dict:
        choice = result["choices"][0]
        usage = result.get("usage", {})
        return {
            "id": result.get("id", f"chatcmpl-{uuid.uuid4().hex}"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self._model_id,
            "choices": [
                {
                    "index": 0,
                    "message": choice.get("message", {"role": "assistant", "content": ""}),
                    "finish_reason": choice.get("finish_reason", "stop"),
                }
            ],
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        }

    def _normalise_completion(self, result: dict) -> dict:
        choice = result["choices"][0]
        usage = result.get("usage", {})
        return {
            "id": result.get("id", f"cmpl-{uuid.uuid4().hex}"),
            "object": "text_completion",
            "created": int(time.time()),
            "model": self._model_id,
            "choices": [
                {
                    "index": 0,
                    "text": choice.get("text", ""),
                    "finish_reason": choice.get("finish_reason", "stop"),
                }
            ],
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        }
