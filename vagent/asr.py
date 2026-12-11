"""Speech recognition.

Two families of local recognisers (sherpa-onnx) behind one interface:

* offline models (Parakeet-TDT-CTC 110M, Moonshine) are *re-decoded
  incrementally*: the growing utterance is decoded every ~250 ms for live
  partials, and once more at the first pause. Parakeet decodes a 3 s utterance
  in ~40 ms on an M2 CPU, so the "final" transcript is ready ~140 ms after the
  user stops talking - before the endpoint timer even fires.
* true streaming transducers (Kroko zipformer) consume 20 ms frames as they
  arrive and only need a short flush at the end.

`ASRWorker` is per session. It owns a single worker thread so decoding never
blocks the event loop and audio is always consumed in order.
"""
from __future__ import annotations

import asyncio
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import ASRConfig
from .events import AudioFrame, EventBus, Transcript
from .protocol import SAMPLE_RATE
from .util import now

log = logging.getLogger("vagent.asr")


# ---------------------------------------------------------------- engines
class ASREngine:
    """A loaded model, shared by all sessions."""

    name = "base"
    streaming = False

    def new_decoder(self) -> "Decoder":
        raise NotImplementedError


class Decoder:
    """Per-utterance state. Only ever touched from one worker thread."""

    def accept(self, x: np.ndarray) -> None:
        raise NotImplementedError

    def partial(self) -> str:
        raise NotImplementedError

    def final(self) -> str:
        raise NotImplementedError


class OfflineEngine(ASREngine):
    def __init__(self, recognizer, name: str) -> None:
        self.rec = recognizer
        self.name = name

    def new_decoder(self) -> Decoder:
        return _OfflineDecoder(self.rec)

    def transcribe(self, x: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(SAMPLE_RATE, x)
        self.rec.decode_stream(s)
        return clean(s.result.text)


class _OfflineDecoder(Decoder):
    TAIL = np.zeros(int(0.2 * SAMPLE_RATE), dtype=np.float32)

    def __init__(self, rec) -> None:
        self.rec = rec
        self.chunks: list[np.ndarray] = []
        self.n = 0
        self._decoded_n = -1
        self._text = ""

    def accept(self, x: np.ndarray) -> None:
        self.chunks.append(x)
        self.n += len(x)

    def _decode(self, pad: bool) -> str:
        if self.n == self._decoded_n:
            return self._text
        audio = np.concatenate(self.chunks + ([self.TAIL] if pad else []))
        s = self.rec.create_stream()
        s.accept_waveform(SAMPLE_RATE, audio)
        self.rec.decode_stream(s)
        self._text = clean(s.result.text)
        self._decoded_n = self.n
        return self._text

    def partial(self) -> str:
        return self._decode(pad=False)

    def final(self) -> str:
        self._decoded_n = -1  # always re-decode with tail padding for the final pass
        return self._decode(pad=True)


class StreamingEngine(ASREngine):
    streaming = True

    def __init__(self, recognizer, name: str) -> None:
        self.rec = recognizer
        self.name = name

    def new_decoder(self) -> Decoder:
        return _StreamingDecoder(self.rec)


class _StreamingDecoder(Decoder):
    PAD = np.zeros(SAMPLE_RATE, dtype=np.float32)  # 1 s flush: lets the encoder see right context

    def __init__(self, rec) -> None:
        self.rec = rec
        self.stream = rec.create_stream()
        self.done: list[str] = []

    def _drain(self) -> None:
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)

    def accept(self, x: np.ndarray) -> None:
        self.stream.accept_waveform(SAMPLE_RATE, x)
        self._drain()

    def partial(self) -> str:
        return clean(" ".join(self.done + [self.rec.get_result(self.stream)]))

    def final(self) -> str:
        """Flush the current segment. The decoder stays usable: if the user keeps
        talking, a fresh stream continues the same utterance."""
        self.stream.accept_waveform(SAMPLE_RATE, self.PAD)
        self.stream.input_finished()
        self._drain()
        self.done.append(self.rec.get_result(self.stream))
        self.stream = self.rec.create_stream()
        return clean(" ".join(self.done))


def load_asr(cfg: ASRConfig) -> ASREngine:
    import sherpa_onnx

    d = cfg.resolved_dir()
    if not d.exists():
        raise FileNotFoundError(f"ASR model not found at {d} - run `make models`")

    def f(pattern: str) -> str:
        return str(next(d.glob(pattern)))

    if cfg.backend == "parakeet":
        rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=f("model*.onnx"), tokens=f("tokens.txt"), num_threads=cfg.threads)
        return OfflineEngine(rec, "parakeet-tdt-ctc-110m")
    if cfg.backend == "moonshine":
        rec = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=f("encoder_model.ort"), decoder=f("decoder_model_merged.ort"),
            tokens=f("tokens.txt"), num_threads=cfg.threads)
        return OfflineEngine(rec, "moonshine-base")
    if cfg.backend == "kroko":
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=f("tokens.txt"), encoder=f("encoder*.onnx"), decoder=f("decoder*.onnx"),
            joiner=f("joiner*.onnx"), num_threads=cfg.threads)
        return StreamingEngine(rec, "kroko-zipformer-streaming")
    raise ValueError(f"unknown ASR backend {cfg.backend!r}")


_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def normalize(text: str) -> str:
    """Comparison key: case/punctuation-insensitive."""
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower()).split())


# ---------------------------------------------------------------- per-session worker
class ASRWorker:
    """Feeds the active utterance to a decoder on a private thread.

    Lifecycle driven by the turn manager:
        begin(preroll)  -> on SpeechStarted (new user turn)
        transcribe()    -> at the first pause (speculative / prefetch)
        finish()        -> at end of turn; returns the final text and resets
    """

    def __init__(self, engine: ASREngine, cfg: ASRConfig, bus: EventBus) -> None:
        self.engine = engine
        self.cfg = cfg
        self.bus = bus
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
        self._decoder: Decoder | None = None
        self.utterance_id = 0
        self._last_partial_t = 0.0
        self._partial_busy = False
        self._last_partial = ""
        self._cached: tuple[int, str] | None = None   # (samples fed, text) from transcribe()
        self._fed = 0
        self._pos = 0                  # next timeline sample to feed
        self._gen = 0                  # bumps when the user resumes; invalidates in-flight transcribe()
        self.timeline = None
        self._tasks: set[asyncio.Task] = set()
        bus.subscribe(AudioFrame, self._on_audio)

    @property
    def active(self) -> bool:
        return self._decoder is not None

    def begin(self, timeline, start_sample: int) -> None:
        """Start a new utterance at `start_sample` (onset minus pre-roll).

        Audio is pulled from the shared AudioTimeline rather than from events,
        so the pre-roll and the live frames can never overlap or leave a gap.
        """
        if self._decoder is not None:
            return  # user resumed inside the same turn: keep accumulating
        self.timeline = timeline
        self.utterance_id += 1
        self._decoder = self.engine.new_decoder()
        self._last_partial = ""
        self._cached = None
        self._fed = 0
        self._pos = max(start_sample, timeline.total - timeline.capacity, 0)
        self._pull()

    def _pull(self) -> None:
        if self._decoder is None or self.timeline is None:
            return
        pcm16 = self.timeline.slice(self._pos)
        self._pos = self.timeline.total
        if len(pcm16) == 0:
            return
        x = pcm16.astype(np.float32) / 32768.0
        self._fed += len(x)
        self._pool.submit(self._decoder.accept, x)

    def _on_audio(self, ev: AudioFrame) -> None:
        if self._decoder is None:
            return
        self._pull()
        t = now()
        if not self._partial_busy and t - self._last_partial_t >= self.cfg.partial_interval_ms / 1000:
            self._last_partial_t = t
            self._partial_busy = True
            task = asyncio.ensure_future(self._emit_partial(self._decoder, self.utterance_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _emit_partial(self, decoder: Decoder, uid: int) -> None:
        try:
            text = await asyncio.get_running_loop().run_in_executor(self._pool, decoder.partial)
        finally:
            self._partial_busy = False
        if uid == self.utterance_id and self._decoder is decoder and text and text != self._last_partial:
            self._last_partial = text
            self.bus.publish(Transcript(text=text, final=False, utterance_id=uid))

    @property
    def last_partial(self) -> str:
        return self._last_partial

    async def transcribe(self) -> str:
        """Best transcript of everything heard so far (used for speculation)."""
        dec = self._decoder
        if dec is None:
            return ""
        self._pull()
        fed, gen = self._fed, self._gen
        text = await asyncio.get_running_loop().run_in_executor(self._pool, dec.final)
        if dec is self._decoder and gen == self._gen:
            self._cached = (fed, text)
        return text

    def note_resumed(self) -> None:
        """User spoke again after a pause: any cached transcript is stale."""
        self._gen += 1
        self._cached = None

    async def finish(self) -> str:
        dec = self._decoder
        if dec is None:
            return ""
        cached = self._cached
        self._decoder = None
        if cached is not None:
            text = cached[1]           # only silence arrived since: reuse, keeps speculation valid
        else:
            self._decoder = dec
            self._pull()
            self._decoder = None
            text = await asyncio.get_running_loop().run_in_executor(self._pool, dec.final)
        self.bus.publish(Transcript(text=text, final=True, utterance_id=self.utterance_id))
        return text

    def cancel(self) -> None:
        self._decoder = None
        self._cached = None

    def close(self) -> None:
        self._decoder = None
        self._pool.shutdown(wait=False, cancel_futures=True)
