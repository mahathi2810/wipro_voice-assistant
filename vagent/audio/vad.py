"""Voice activity detection and speech segmentation.

`SileroVAD` runs the Silero v5 ONNX model directly through onnxruntime (no
torch), one 32 ms frame at a time, ~0.1 ms per frame on a laptop CPU.
`EnergyVAD` is an adaptive-noise-floor baseline used for comparison and as a
no-model fallback.

`VadSegmenter` turns per-frame speech probabilities into SpeechStarted /
SpeechStopped events with hysteresis, and maps sample positions back to server
wall-clock so downstream latency numbers are measured from when the user
actually stopped talking, not from when we noticed.
"""
from __future__ import annotations

import logging
import math
from collections import deque
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import VADConfig
from ..events import AudioFrame, EventBus, SpeechStarted, SpeechStopped, VadLevel
from ..protocol import SAMPLE_RATE

log = logging.getLogger("vagent.vad")

FRAME = 512                       # Silero v5 frame at 16 kHz = 32 ms
FRAME_MS = FRAME * 1000 / SAMPLE_RATE


class FrameScorer(Protocol):
    def __call__(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


def load_silero_session(path: str | Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class SileroVAD:
    """Stateful wrapper: one instance per audio stream, the ORT session is shared."""

    CONTEXT = 64

    def __init__(self, session) -> None:
        self._session = session
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -self.CONTEXT:]
        return float(out[0, 0])


class EnergyVAD:
    """Energy detector with an adaptive noise floor. Returns a pseudo-probability."""

    def __init__(self, snr_db: float = 9.0) -> None:
        self.snr_db = snr_db
        self.reset()

    def reset(self) -> None:
        self._floor = -60.0

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)) + 1e-9)
        db = 20 * math.log10(rms)
        # floor follows quiet frames quickly and loud frames very slowly
        rate = 0.15 if db < self._floor else 0.002
        self._floor += rate * (db - self._floor)
        self._floor = max(self._floor, -80.0)
        snr = db - self._floor
        return 1.0 / (1.0 + math.exp(-(snr - self.snr_db) / 2.0))


class AudioTimeline:
    """Rolling buffer of the session's input audio + sample-index -> clock mapping.

    The client streams audio in real time, so sample n was captured at
    t0 + n/sr. Packets can only arrive late (never early), so t0 is estimated
    as the minimum of (arrival - end_sample/sr) over a recent window, which
    filters out network and scheduling jitter.
    """

    def __init__(self, seconds: float = 30.0, window_s: float = 3.0) -> None:
        self.capacity = int(SAMPLE_RATE * seconds)
        self._buf = np.zeros(self.capacity, dtype=np.int16)
        self.total = 0
        self._anchors: deque[tuple[int, float]] = deque()
        self._window = int(window_s * SAMPLE_RATE)

    def append(self, pcm: np.ndarray, arrival: float) -> None:
        n = len(pcm)
        if n >= self.capacity:
            pcm = pcm[-self.capacity:]
        start = self.total % self.capacity
        first = min(len(pcm), self.capacity - start)
        self._buf[start:start + first] = pcm[:first]
        if first < len(pcm):
            self._buf[: len(pcm) - first] = pcm[first:]
        self.total += n
        self._anchors.append((self.total, arrival - self.total / SAMPLE_RATE))
        while self._anchors and self._anchors[0][0] < self.total - self._window:
            self._anchors.popleft()

    @property
    def t0(self) -> float:
        return min(a[1] for a in self._anchors) if self._anchors else 0.0

    def time_of(self, sample: int) -> float:
        return self.t0 + sample / SAMPLE_RATE

    def slice(self, start: int, end: int | None = None) -> np.ndarray:
        end = self.total if end is None else min(end, self.total)
        start = max(start, self.total - self.capacity, 0)
        if end <= start:
            return np.zeros(0, dtype=np.int16)
        idx = np.arange(start, end) % self.capacity
        return self._buf[idx]


class VadSegmenter:
    """Hysteresis state machine over per-frame speech probabilities."""

    def __init__(self, cfg: VADConfig, scorer: FrameScorer, bus: EventBus, timeline: AudioTimeline) -> None:
        self.cfg = cfg
        self.scorer = scorer
        self.bus = bus
        self.timeline = timeline
        self.agent_speaking = False       # set by the turn manager; switches to barge-in thresholds
        self._pending = np.zeros(0, dtype=np.float32)
        self._next_sample = 0             # timeline index of self._pending[0]
        self.in_speech = False
        self._run = 0
        self._candidate = 0
        self._silence = 0
        self._onset = 0
        self._last_voiced_end = 0
        self._frames = 0
        self.last_prob = 0.0

    def reset(self) -> None:
        self.scorer.reset()
        self.in_speech = False
        self._run = self._silence = 0

    def on_audio(self, ev: AudioFrame) -> None:
        # (the session has already appended this audio to the shared timeline)
        x = ev.pcm.astype(np.float32) / 32768.0
        if len(self._pending) == 0:
            self._next_sample = ev.start_sample
        self._pending = np.concatenate([self._pending, x]) if len(self._pending) else x
        while len(self._pending) >= FRAME:
            frame, self._pending = self._pending[:FRAME], self._pending[FRAME:]
            s0 = self._next_sample
            self._next_sample += FRAME
            self._step(self.scorer(frame), s0, s0 + FRAME)

    # -- core state machine ------------------------------------------------
    def _step(self, prob: float, s0: int, s1: int) -> None:
        cfg = self.cfg
        self.last_prob = prob
        self._frames += 1
        if self.agent_speaking:
            thr, onset_frames = cfg.bargein_threshold, _frames(cfg.bargein_onset_ms)
        else:
            thr, onset_frames = cfg.threshold, _frames(cfg.onset_ms)

        if not self.in_speech:
            if prob >= thr:
                self._run += 1
                if self._run == 1:
                    self._candidate = s0
                if self._run >= onset_frames:
                    self.in_speech = True
                    self._silence = 0
                    self._onset = self._candidate
                    self._last_voiced_end = s1
                    self.bus.publish(SpeechStarted(
                        onset_sample=self._onset,
                        onset_t=self.timeline.time_of(self._onset),
                        during_agent=self.agent_speaking,
                    ))
            else:
                self._run = 0
        else:
            if prob >= cfg.neg_threshold:
                self._last_voiced_end = s1
                self._silence = 0
            else:
                self._silence += 1
                if self._silence >= _frames(cfg.stop_ms):
                    self.in_speech = False
                    self._run = 0
                    self.bus.publish(SpeechStopped(
                        end_sample=self._last_voiced_end,
                        end_t=self.timeline.time_of(self._last_voiced_end),
                        speech_ms=(self._last_voiced_end - self._onset) * 1000 / SAMPLE_RATE,
                    ))
        if self._frames % 3 == 0:  # ~10 Hz level meter for the UI
            self.bus.publish(VadLevel(prob=prob, speaking=self.in_speech))


def _frames(ms: int) -> int:
    return max(1, math.ceil(ms / FRAME_MS))


def frame_probs(scorer: FrameScorer, pcm16: np.ndarray) -> np.ndarray:
    """Offline helper for evaluation: probability for every 32 ms frame."""
    x = pcm16.astype(np.float32) / 32768.0
    n = len(x) // FRAME
    scorer.reset()
    return np.array([scorer(x[i * FRAME:(i + 1) * FRAME]) for i in range(n)], dtype=np.float32)
