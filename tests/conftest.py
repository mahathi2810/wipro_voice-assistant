"""Shared test doubles.

The unit and end-to-end tests run without any downloaded model or Ollama: the
VAD is the energy detector, ASR is a fake that "recognises" a fixed sentence
whenever it was fed enough loud audio, the LLM is the echo client and TTS the
tone synthesiser. Everything else - event bus, turn-taking, speculation,
barge-in, transport - is the production code.
"""
from __future__ import annotations

import numpy as np
import pytest

from vagent.asr import ASREngine, Decoder
from vagent.config import Settings


class FakeDecoder(Decoder):
    def __init__(self, text: str) -> None:
        self.text = text
        self.loud = 0

    def accept(self, x: np.ndarray) -> None:
        self.loud += int((np.abs(x) > 0.05).sum())

    def partial(self) -> str:
        return self.final()

    def final(self) -> str:
        return self.text if self.loud > 1600 else ""      # >= ~0.1 s of loud signal


class FakeASR(ASREngine):
    name = "fake-asr"

    def __init__(self, text: str = "what can you see right now") -> None:
        self.text = text

    def new_decoder(self) -> Decoder:
        return FakeDecoder(self.text)


def speechlike(seconds: float, dbfs: float = -18.0, seed: int = 0) -> np.ndarray:
    """Syllable-modulated band noise: loud enough for the energy VAD, int16."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 16000)
    x = rng.standard_normal(n)
    x = np.convolve(x, np.ones(6) / 6, mode="same")                  # crude low-pass
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 4.0 * np.arange(n) / 16000)  # ~4 syllables/s
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * env
    return np.clip(x * 32768 * 10 ** (dbfs / 20), -32768, 32767).astype(np.int16)


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings()
    s.metrics_dir = str(tmp_path / "runs")
    s.vad.backend = "energy"
    s.llm.backend = "echo"
    s.tts.backend = "tone"
    s.vision.mode = "off"
    s.vision.backend = "none"
    return s
