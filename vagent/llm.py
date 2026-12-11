"""Streaming chat clients for the reasoning model and the vision captioner.

Backends
  ollama     local models via Ollama's native /api/chat (default)
  openai     any OpenAI-compatible endpoint: Groq, OpenAI, vLLM, LM Studio, ...
  anthropic  Claude via the official `anthropic` SDK
  echo       deterministic offline stand-in (tests, demos without a model)

All clients stream text deltas and are cancelled by cancelling the consuming
task: the HTTP stream is closed, which stops generation server-side too.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

log = logging.getLogger("vagent.llm")


@dataclass
class LLMRequest:
    system: str
    messages: list[dict]                 # [{"role": "user"|"assistant", "content": str}, ...]
    images: list[bytes] = field(default_factory=list)   # JPEGs attached to the last user message
    max_tokens: int = 160
    temperature: float = 0.6


@dataclass
class LLMUsage:
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None


class LLMClient:
    name = "base"
    supports_images = False

    def __init__(self) -> None:
        self.last_usage = LLMUsage()

    def stream(self, req: LLMRequest) -> AsyncIterator[str]:
        raise NotImplementedError

    async def complete(self, req: LLMRequest) -> str:
        return "".join([d async for d in self.stream(req)])

    async def warmup(self, system: str) -> None:
        """Load weights and prime the prompt cache with the system prompt."""
        req = LLMRequest(system=system, messages=[{"role": "user", "content": "Hi"}], max_tokens=1)
        try:
            await self.complete(req)
        except Exception as e:  # warmup failures are reported, not fatal
            log.warning("%s warmup failed: %s", self.name, e)

    async def aclose(self) -> None:
        pass


def _b64(img: bytes) -> str:
    return base64.b64encode(img).decode("ascii")


# ---------------------------------------------------------------- Ollama
class OllamaClient(LLMClient):
    def __init__(self, model: str, base_url: str = "", num_ctx: int = 4096, think: str = "",
                 vision: bool = False) -> None:
        super().__init__()
        self.model = model
        self.name = f"ollama:{model}"
        self.num_ctx = num_ctx
        self.think = think
        self.supports_images = vision
        self._http = httpx.AsyncClient(
            base_url=base_url or "http://localhost:11434",
            timeout=httpx.Timeout(120.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4),
        )

    def _payload(self, req: LLMRequest) -> dict:
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + [dict(m) for m in req.messages]
        if req.images:
            msgs[-1]["images"] = [_b64(i) for i in req.images]
        payload = {
            "model": self.model,
            "messages": msgs,
            "stream": True,
            "keep_alive": "30m",
            # num_ctx must stay identical across calls or Ollama reloads the model
            "options": {"num_predict": req.max_tokens, "temperature": req.temperature, "num_ctx": self.num_ctx},
        }
        if self.think:
            payload["think"] = self.think.lower() in ("1", "true", "yes")
        return payload

    async def stream(self, req: LLMRequest) -> AsyncIterator[str]:
        async with self._http.stream("POST", "/api/chat", json=self._payload(req)) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"ollama {r.status_code}: {body}")
            async for line in r.aiter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if "error" in d:
                    raise RuntimeError(f"ollama: {d['error']}")
                delta = d.get("message", {}).get("content", "")
                if delta:
                    yield delta
                if d.get("done"):
                    self.last_usage = LLMUsage(d.get("prompt_eval_count"), d.get("eval_count"))

    async def available(self) -> bool:
        try:
            r = await self._http.get("/api/tags", timeout=3.0)
            names = {m["name"] for m in r.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except Exception:
            return False

    async def aclose(self) -> None:
        await self._http.aclose()


# ---------------------------------------------------------------- OpenAI-compatible
class OpenAICompatClient(LLMClient):
    def __init__(self, model: str, base_url: str, api_key: str = "", vision: bool = True) -> None:
        super().__init__()
        self.model = model
        self.name = f"openai:{model}"
        self.supports_images = vision
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(
            base_url=base_url or "https://api.openai.com/v1",
            headers=headers,
            timeout=httpx.Timeout(120.0, connect=5.0),
            http2=False,
        )

    async def stream(self, req: LLMRequest) -> AsyncIterator[str]:
        msgs: list[dict] = ([{"role": "system", "content": req.system}] if req.system else []) + \
            [dict(m) for m in req.messages]
        if req.images:
            parts = [{"type": "text", "text": msgs[-1]["content"]}]
            parts += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(i)}"}}
                      for i in req.images]
            msgs[-1]["content"] = parts
        payload = {
            "model": self.model,
            "messages": msgs,
            "stream": True,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream_options": {"include_usage": True},
        }
        async with self._http.stream("POST", "/chat/completions", json=payload) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"{self.name} {r.status_code}: {body}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                d = json.loads(data)
                if d.get("usage"):
                    u = d["usage"]
                    self.last_usage = LLMUsage(u.get("prompt_tokens"), u.get("completion_tokens"))
                for choice in d.get("choices", []):
                    delta = (choice.get("delta") or {}).get("content")
                    if delta:
                        yield delta

    async def aclose(self) -> None:
        await self._http.aclose()


# ---------------------------------------------------------------- Anthropic (Claude)
class AnthropicClient(LLMClient):
    supports_images = True

    def __init__(self, model: str, api_key: str = "", effort: str = "low") -> None:
        super().__init__()
        import anthropic

        self.model = model
        self.name = f"anthropic:{model}"
        self.effort = effort
        # No key given: the SDK falls back to ANTHROPIC_API_KEY / `ant auth login` credentials.
        self._client = anthropic.AsyncAnthropic(api_key=api_key or None, max_retries=1)

    async def stream(self, req: LLMRequest) -> AsyncIterator[str]:
        msgs = [dict(m) for m in req.messages]
        if req.images:
            blocks = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(i)}}
                      for i in req.images]
            msgs[-1]["content"] = blocks + [{"type": "text", "text": msgs[-1]["content"]}]
        kwargs = dict(model=self.model, max_tokens=max(req.max_tokens, 1), messages=msgs)
        if req.system:
            # stable system prompt first so it is served from the prompt cache
            kwargs["system"] = [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}]
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        async with self._client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
            u = final.usage
            self.last_usage = LLMUsage(u.input_tokens, u.output_tokens, getattr(u, "cache_read_input_tokens", None))

    async def aclose(self) -> None:
        await self._client.close()


# ---------------------------------------------------------------- offline stand-in
class EchoClient(LLMClient):
    """Answers instantly from a template. Lets the whole pipeline run with no model."""

    name = "echo"
    supports_images = True

    def __init__(self, token_delay_ms: float = 15.0, ttft_ms: float = 40.0) -> None:
        super().__init__()
        self.token_delay = token_delay_ms / 1000
        self.ttft = ttft_ms / 1000

    async def stream(self, req: LLMRequest) -> AsyncIterator[str]:
        last = req.messages[-1]["content"] if req.messages else ""
        said = last.rsplit("User said:", 1)[-1].strip().strip('"') if "User said:" in last else last
        if req.max_tokens <= 1:
            yield "Hi"
            return
        if req.images and "describe" in last.lower():
            reply = "A person sitting in front of the camera."
        else:
            reply = (f"You said: {said} " if said else "") + \
                "This is the offline echo model, so I can only repeat what I heard. " \
                "Configure a real language model to have a proper conversation."
        await asyncio.sleep(self.ttft)
        for i, word in enumerate(reply.split(" ")):
            if i:
                await asyncio.sleep(self.token_delay)
            yield (" " if i else "") + word
        self.last_usage = LLMUsage(len(last) // 4, len(reply) // 4)


def make_client(backend: str, model: str, base_url: str = "", api_key: str = "", *,
                num_ctx: int = 4096, think: str = "", effort: str = "low", vision: bool = False) -> LLMClient:
    if backend == "ollama":
        return OllamaClient(model, base_url, num_ctx=num_ctx, think=think, vision=vision)
    if backend == "openai":
        return OpenAICompatClient(model, base_url, api_key, vision=True)
    if backend == "anthropic":
        return AnthropicClient(model, api_key, effort=effort)
    if backend == "echo":
        return EchoClient()
    raise ValueError(f"unknown LLM backend {backend!r}")


def elapsed_ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000
