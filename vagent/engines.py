"""Models that are loaded once per process and shared by every session."""
from __future__ import annotations

import asyncio
import io
import logging
from pathlib import Path

import numpy as np

from .asr import ASREngine, load_asr
from .audio.vad import EnergyVAD, SileroVAD, load_silero_session
from .config import Settings
from .llm import LLMClient, OllamaClient, make_client
from .pipeline.conversation import system_prompt
from .tts import TTSService, ToneTTS, load_tts
from .util import now

log = logging.getLogger("vagent.engines")


class Engines:
    def __init__(self, s: Settings, *, asr: ASREngine | None = None, tts: TTSService | None = None,
                 llm: LLMClient | None = None, vision_llm: LLMClient | None | bool = False) -> None:
        self.settings = s
        self.status: dict = {}

        self.vad_session = None
        if s.vad.backend == "silero" and Path(s.vad.model_path).exists():
            self.vad_session = load_silero_session(s.vad.model_path)
        elif s.vad.backend == "silero":
            log.warning("Silero model missing at %s - falling back to energy VAD (run `make models`)",
                        s.vad.model_path)
        self.status["vad"] = "silero-v5" if self.vad_session is not None else "energy"

        self.asr = asr if asr is not None else load_asr(s.asr)
        self.status["asr"] = self.asr.name

        if tts is None:
            try:
                tts = TTSService(load_tts(s.tts))
            except Exception as e:
                log.warning("TTS backend %r unavailable (%s) - using tone synthesiser", s.tts.backend, e)
                tts = TTSService(ToneTTS())
        self.tts = tts
        self.status["tts"] = tts.engine.name

        self.llm = llm if llm is not None else make_client(
            s.llm.backend, s.llm.model, s.llm.base_url, s.llm.api_key,
            num_ctx=s.llm.context_tokens, think=s.llm.think, effort=s.llm.effort, vision=s.llm.vision)
        self.status["llm"] = self.llm.name

        if vision_llm is False:   # not injected: build from config
            if s.vision.mode in ("caption", "hybrid") and s.vision.backend != "none":
                vision_llm = make_client(s.vision.backend, s.vision.model, s.vision.base_url, s.vision.api_key,
                                         num_ctx=s.vision.context_tokens, vision=True)
            else:
                vision_llm = None
        self.vision_llm = vision_llm
        self.status["vision"] = f"{s.vision.mode}:{vision_llm.name if vision_llm else 'none'}"
        if s.vision.mode in ("image", "hybrid") and not self.llm.supports_images:
            log.warning("VISION_MODE=%s but %s does not take images; only captions will be used. "
                        "Set LLM_VISION=true for a vision-capable Ollama model.", s.vision.mode, self.llm.name)

    @property
    def token_backend(self) -> str:
        return "anthropic" if self.settings.llm.backend == "anthropic" else "qwen"

    def vad_scorer(self):
        return SileroVAD(self.vad_session) if self.vad_session is not None else EnergyVAD()

    async def warmup(self) -> None:
        """Load every model and run it once so the first real turn is not a cold start."""
        t0 = now()
        silence = np.zeros(16000, dtype=np.float32)
        dec = self.asr.new_decoder()
        await asyncio.to_thread(lambda: (dec.accept(silence), dec.final()))
        await asyncio.to_thread(self.tts.warmup)
        await self.llm.warmup(system_prompt(self.settings.assistant_name))
        if self.vision_llm is not None:
            from PIL import Image

            from .llm import LLMRequest
            buf = io.BytesIO()
            Image.new("RGB", (64, 48), (128, 128, 128)).save(buf, format="JPEG")
            try:
                await self.vision_llm.complete(LLMRequest(system="", messages=[{"role": "user", "content": "Describe this image."}],
                                                          images=[buf.getvalue()], max_tokens=1))
            except Exception as e:
                log.warning("vision model warmup failed: %s", e)
        self.status["warmup_ms"] = round((now() - t0) * 1000)
        log.info("engines ready in %d ms: %s", self.status["warmup_ms"], self.status)

    async def health(self) -> dict:
        out = dict(self.status)
        for key, client in (("llm_ok", self.llm), ("vision_ok", self.vision_llm)):
            if isinstance(client, OllamaClient):
                out[key] = await client.available()
        return out

    async def close(self) -> None:
        await self.llm.aclose()
        if self.vision_llm is not None:
            await self.vision_llm.aclose()
        self.tts.close()
