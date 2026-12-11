"""One agent response: LLM tokens -> speakable chunks -> TTS -> audio out.

Three things run concurrently and are joined by an asyncio.Queue:

    LLM stream ──deltas──► SpeechChunker ──chunks──► TTS worker ──pcm──► AudioOutput

so the first clause is being synthesised while the model is still writing the
second, and the first audio packet leaves before the reply is complete.

A job can start *held*: it runs speculatively during the user's pause and
buffers its audio until the turn manager confirms the turn really ended
(`commit()`), or throws everything away if the user keeps talking
(`cancel()`). Cancellation is immediate: the HTTP stream to the model is
closed, the TTS thread stops before its next sentence, and nothing more
reaches the client for this response id.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Awaitable, Callable

import numpy as np

from ..config import TTSConfig
from ..events import EventBus, ResponseDone, ResponseText
from ..llm import LLMClient, LLMRequest
from ..tts import TTSService
from ..util import now
from .chunker import SpeechChunker
from .metrics import JobTiming
from .output import AudioOutput

log = logging.getLogger("vagent.response")

RequestBuilder = Callable[["ResponseJob"], Awaitable[LLMRequest]]


class ResponseJob:
    def __init__(self, rid: int, user_text: str, build: RequestBuilder, llm: LLMClient, tts: TTSService,
                 tts_cfg: TTSConfig, output: AudioOutput, bus: EventBus, *, held: bool,
                 on_finish: Callable[["ResponseJob"], None] | None = None) -> None:
        self.id = rid
        self.user_text = user_text
        self.user_content = user_text      # what goes into history (set by the request builder)
        self._build = build
        self.llm = llm
        self.tts = tts
        self.tts_cfg = tts_cfg
        self.output = output
        self.bus = bus
        self.held = held
        self.on_finish = on_finish
        self.timing = JobTiming(created=now())
        self.text = ""
        self.cancelled = False
        self.cancel_reason = ""
        self.error: str | None = None
        self._stop = threading.Event()
        self._held_audio: list[tuple[np.ndarray, int, str]] = []
        self._held_text: list[str] = []
        self._task: asyncio.Task | None = None
        self._queue: asyncio.Queue[tuple[str, bool] | None] = asyncio.Queue()
        self.finished = asyncio.Event()
        self.first_audio = asyncio.Event()
        self.answer_audio = asyncio.Event()     # first audio of the model's answer (after any ack)

    # -- control -----------------------------------------------------------
    def start(self) -> None:
        self._task = asyncio.ensure_future(self._run())
        self._task.set_name(f"response-{self.id}")

    def commit(self) -> None:
        """The turn is real: release buffered audio and stream from now on."""
        if not self.held or self.cancelled:
            return
        self.held = False
        for delta in self._held_text:
            self.bus.publish(ResponseText(response_id=self.id, delta=delta))
        self._held_text.clear()
        for pcm, sr, text in self._held_audio:
            self._send(pcm, sr, text)
        self._held_audio.clear()

    def cancel(self, reason: str) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        self.cancel_reason = reason
        self._stop.set()
        self._held_audio.clear()
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def say(self, text: str) -> None:
        """Speak `text` right away, ahead of the model's answer (used for a short
        acknowledgement while the request is still waiting on the camera)."""
        if self.cancelled:
            return
        self.text += text + " "
        self._emit_text(text + " ")
        self._queue.put_nowait((text, False))

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    # -- work --------------------------------------------------------------
    def _send(self, pcm: np.ndarray, sr: int, text: str) -> None:
        t = self.output.play(self.id, pcm, sr, text)
        if self.timing.first_audio_sent is None:
            self.timing.first_audio_sent = t
            self.first_audio.set()

    def _emit_audio(self, pcm: np.ndarray, sr: int, text: str) -> None:
        if self.cancelled:
            return
        if self.held:
            self._held_audio.append((pcm, sr, text))
        else:
            self._send(pcm, sr, text)

    def _emit_text(self, delta: str) -> None:
        if self.held:
            self._held_text.append(delta)
        else:
            self.bus.publish(ResponseText(response_id=self.id, delta=delta))

    async def _run(self) -> None:
        queue = self._queue
        tts_task = asyncio.ensure_future(self._tts_loop(queue))
        try:
            req = await self._build(self)
            self.timing.request_ready = now()
            chunker = SpeechChunker(self.tts_cfg.first_chunk_words, self.tts_cfg.max_chunk_words)
            self.timing.llm_request = now()
            async for delta in self.llm.stream(req):
                if self.timing.llm_first_token is None:
                    self.timing.llm_first_token = now()
                self.text += delta
                self._emit_text(delta)
                for piece in chunker.push(delta):
                    self._chunk(queue, piece)
            for piece in chunker.flush():
                self._chunk(queue, piece)
            self.timing.llm_done = now()
            u = self.llm.last_usage
            self.timing.prompt_tokens, self.timing.output_tokens = u.prompt_tokens, u.output_tokens
            queue.put_nowait(None)
            await tts_task
        except asyncio.CancelledError:
            self._stop.set()
            tts_task.cancel()
            await asyncio.gather(tts_task, return_exceptions=True)
            self.cancelled = True
        except Exception as e:  # model down, bad key, ...: say so instead of going silent
            log.exception("response %d failed", self.id)
            self.error = str(e)
            tts_task.cancel()
            await asyncio.gather(tts_task, return_exceptions=True)
        finally:
            self.timing.done = now()
            self.finished.set()
            self.bus.publish(ResponseDone(response_id=self.id, text=self.text.strip(), cancelled=self.cancelled,
                                          reason=self.cancel_reason or (self.error or "")))
            if self.on_finish is not None:
                self.on_finish(self)

    def _chunk(self, queue: asyncio.Queue, piece: str) -> None:
        if self.timing.first_chunk is None:
            self.timing.first_chunk = now()
            self.timing.first_chunk_text = piece
        queue.put_nowait((piece, True))

    async def _tts_loop(self, queue: asyncio.Queue) -> None:
        while True:
            item = await queue.get()
            if item is None or self.cancelled:
                return
            piece, is_answer = item
            label = piece           # text is attached to the first audio of each piece only
            async for pcm in self.tts.stream(piece, self._stop):
                if self.timing.tts_first_audio is None:
                    self.timing.tts_first_audio = now()
                if is_answer and self.timing.answer_first_audio is None:
                    self.timing.answer_first_audio = now()
                    self.answer_audio.set()
                self._emit_audio(pcm, self.tts.sample_rate, label)
                label = ""
