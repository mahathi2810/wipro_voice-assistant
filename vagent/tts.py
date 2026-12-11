"""Text-to-speech.

`PiperTTS` (VITS, ONNX) synthesises a 6-word clause in ~60 ms on an M2 CPU and
yields audio one sentence at a time, so the first sentence of a chunk is on the
wire while the next one is still being generated.

`ToneTTS` is a model-free stand-in (syllable-like tone bursts) used by the test
suite and when no voice model is installed.

All synthesis runs on one dedicated thread; `TTSService.stream()` bridges the
blocking generator into asyncio and supports cancellation between sentences.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator, Iterator

import numpy as np

from .config import TTSConfig

log = logging.getLogger("vagent.tts")


class TTSEngine:
    sample_rate: int = 22050
    name = "base"

    def synthesize(self, text: str) -> Iterator[np.ndarray]:
        """Blocking. Yields int16 mono chunks (normally one per sentence)."""
        raise NotImplementedError


class PiperTTS(TTSEngine):
    def __init__(self, cfg: TTSConfig) -> None:
        import onnxruntime as ort
        from piper_tts import PiperVoice, SynthesisConfig

        self.voice = PiperVoice.load(cfg.voice)
        # Piper's default session uses every core, efficiency cores included; pinning
        # it to a few threads is both faster and far more consistent (p50 45 vs 48 ms,
        # max 58 vs 73 ms on an M2) and leaves room for the recogniser.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = cfg.threads
        opts.inter_op_num_threads = 1
        self.voice.session = ort.InferenceSession(cfg.voice, sess_options=opts, providers=["CPUExecutionProvider"])
        self.sample_rate = self.voice.config.sample_rate
        self.syn = SynthesisConfig(length_scale=cfg.length_scale)
        self.name = f"piper:{cfg.voice.rsplit('/', 1)[-1].removesuffix('.onnx')}"

    def synthesize(self, text: str) -> Iterator[np.ndarray]:
        for chunk in self.voice.synthesize(text, syn_config=self.syn):
            yield chunk.audio_int16_array


class ToneTTS(TTSEngine):
    """Deterministic, instant 'speech': one 180 ms tone burst per syllable-ish unit."""

    name = "tone"

    def __init__(self, sample_rate: int = 16000, ms_per_char: float = 55.0) -> None:
        self.sample_rate = sample_rate
        self.ms_per_char = ms_per_char

    def synthesize(self, text: str) -> Iterator[np.ndarray]:
        words = text.split() or ["."]
        out = []
        for i, w in enumerate(words):
            n = int(self.sample_rate * self.ms_per_char * (len(w) + 1) / 1000)
            t = np.arange(n) / self.sample_rate
            f = 180 + 40 * (i % 4)
            env = np.sin(np.pi * np.arange(n) / n)
            out.append(0.2 * env * np.sin(2 * np.pi * f * t))
        yield (np.concatenate(out) * 32767).astype(np.int16)


def load_tts(cfg: TTSConfig) -> TTSEngine:
    if cfg.backend == "tone":
        return ToneTTS()
    if cfg.backend == "piper":
        return PiperTTS(cfg)
    raise ValueError(f"unknown TTS backend {cfg.backend!r}")


class TTSService:
    """Async front-end over a TTS engine with a single synthesis thread."""

    def __init__(self, engine: TTSEngine) -> None:
        self.engine = engine
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    @property
    def sample_rate(self) -> int:
        return self.engine.sample_rate

    async def stream(self, text: str, cancel: threading.Event) -> AsyncIterator[np.ndarray]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        done = object()

        def work() -> None:
            try:
                for pcm in self.engine.synthesize(text):
                    if cancel.is_set():
                        break
                    loop.call_soon_threadsafe(q.put_nowait, pcm)
            except Exception as e:  # surfaced to the consumer
                loop.call_soon_threadsafe(q.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, done)

        self._pool.submit(work)
        while True:
            item = await q.get()
            if item is done:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def warmup(self) -> None:
        for _ in self.engine.synthesize("Hello there."):
            pass

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
