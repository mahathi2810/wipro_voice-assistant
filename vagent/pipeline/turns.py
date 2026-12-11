"""Turn-taking: endpointing, speculative prefetch, commit, and barge-in.

State machine (what the agent is doing):

    listening ──SpeechStarted──► user_speaking ──endpoint──► thinking ──first audio──► speaking
        ▲                             ▲  │                      │                        │
        │                             │  └── pause: prefetch ───┘ (speculative job)      │
        │                             └──────── SpeechStarted (barge-in: cancel) ────────┤
        └───────────────────────────── playback drained ─────────────────────────────────┘

Latency strategy. "The user finished" is only knowable after some silence,
and waiting for it is the single largest chunk of a naive pipeline's latency.
So at the first pause (VAD stop, ~96 ms after the last voiced frame) we:
  1. finalise the transcript of what was said so far (~40 ms),
  2. pick the endpoint delay from the words: 300 ms normally, longer if the
     sentence obviously isn't finished ("...and", "the", "um"),
  3. start the whole response pipeline *speculatively* with audio held back.
If the user resumes, the speculative job is cancelled (it never made a sound).
If the endpoint timer fires, the job is committed and its already-synthesised
audio goes out immediately - TTFAB becomes max(endpoint, pipeline) instead of
endpoint + pipeline.

Barge-in. Any SpeechStarted while a committed response is generating or
playing cancels it on the spot (same event-loop tick): the job's HTTP stream
and TTS are stopped, an `interrupt` goes to the client to flush its playback
queue, and history keeps only the words the user actually heard.
"""
from __future__ import annotations

import asyncio
import itertools
import logging
from dataclasses import dataclass, field

from ..asr import ASRWorker, normalize
from ..audio.vad import VadSegmenter
from ..config import Settings
from ..events import (AgentState, ClientPlayback, EventBus, Metrics, ResponseAudio, SpeechStarted,
                      SpeechStopped, UserTurn)
from ..llm import LLMClient, LLMRequest
from ..protocol import SAMPLE_RATE
from ..tts import TTSService
from ..util import TaskGroup, now
from ..vision.pipeline import VisionPipeline, is_visual
from .conversation import Conversation, user_message
from .metrics import BargeInRecord, MetricsLog, TurnRecord
from .output import AudioOutput
from .responder import ResponseJob

log = logging.getLogger("vagent.turns")

# Said while a visual question waits for the camera description (rotated).
ACKS = ("Let me take a look.", "One sec, let me look.", "Hmm, let me see.")

# Words that almost never end an utterance: wait longer before answering.
INCOMPLETE = {
    "and", "but", "or", "so", "because", "the", "a", "an", "to", "of", "in", "on", "with", "for",
    "my", "your", "is", "are", "was", "um", "uh", "er", "like", "if", "then", "that", "which",
    "about", "from", "at", "by", "as", "than", "into", "can", "could", "would", "should", "will",
    "i", "we", "you", "it's", "i'm", "what's", "and,", "also",
}


@dataclass
class _PendingBargeIn:
    record: BargeInRecord
    ack: asyncio.Event = field(default_factory=asyncio.Event)


class TurnManager:
    def __init__(self, *, settings: Settings, bus: EventBus, vad: VadSegmenter, asr: ASRWorker,
                 vision: VisionPipeline, llm: LLMClient, tts: TTSService, output: AudioOutput,
                 conversation: Conversation, metrics: MetricsLog, tasks: TaskGroup) -> None:
        self.cfg = settings
        self.bus = bus
        self.vad = vad
        self.asr = asr
        self.vision = vision
        self.llm = llm
        self.tts = tts
        self.output = output
        self.conversation = conversation
        self.metrics = metrics
        self.tasks = tasks

        self.state = "listening"
        self.turn: TurnRecord | None = None        # user turn being spoken / endpointed
        self.spec: ResponseJob | None = None       # speculative job for that turn
        self.active: ResponseJob | None = None     # committed job (thinking / speaking)
        self._turn_of: dict[int, TurnRecord] = {}
        self._commit_timer: asyncio.TimerHandle | None = None
        self._drain_timer: asyncio.TimerHandle | None = None
        self._seg = 0                              # bumps on every SpeechStarted
        self._carry = ""                           # words from a turn merged into the next one
        self._turn_ids = itertools.count(1)
        self._rids = itertools.count(1)
        self._bargeins: dict[int, _PendingBargeIn] = {}

        bus.subscribe(SpeechStarted, self.on_speech_started)
        bus.subscribe(SpeechStopped, self.on_speech_stopped)
        bus.subscribe(ClientPlayback, self.on_client_playback)
        bus.subscribe(ResponseAudio, self.on_audio_out)

    # ------------------------------------------------------------------ state
    def _set_state(self, state: str) -> None:
        if state != self.state:
            prev, self.state = self.state, state
            self.vad.agent_speaking = state == "speaking"
            self.bus.publish(AgentState(state=state, prev=prev))

    # ------------------------------------------------------------------ VAD events
    def on_speech_started(self, ev: SpeechStarted) -> None:
        self._seg += 1
        if self._commit_timer is not None:
            self._commit_timer.cancel()
            self._commit_timer = None
        if self.spec is not None:                       # user resumed: drop the speculation
            self.spec.cancel("user_resumed")
            self.spec = None

        if self.active is not None and (self.active.running or self.output.is_playing()):
            if self.cfg.turn.bargein:
                self._barge_in(ev)

        if self.turn is None:
            self.turn = TurnRecord(turn_id=next(self._turn_ids), speech_start_t=ev.onset_t)
            preroll = int(self.cfg.vad.preroll_ms * SAMPLE_RATE / 1000)
            self.asr.begin(self.vad.timeline, ev.onset_sample - preroll)
        else:
            self.turn.pauses += 1
            self.asr.note_resumed()
        self.vision.on_speech_start()
        self._set_state("user_speaking")

    def on_speech_stopped(self, ev: SpeechStopped) -> None:
        turn = self.turn
        if turn is None:
            return
        turn.speech_end_t = ev.end_t
        turn.vad_stop_t = ev.t
        self.vision.on_speech_end()
        self.tasks.spawn(self._on_pause(turn, self._seg), name=f"pause-{turn.turn_id}")

    async def _on_pause(self, turn: TurnRecord, seg: int) -> None:
        text = await self.asr.transcribe()
        if seg != self._seg or turn is not self.turn:
            return                                      # user resumed meanwhile
        turn.asr_done_t = now()
        full = f"{self._carry} {text}".strip()
        turn.endpoint_ms = self._endpoint_ms(full)
        deadline = turn.speech_end_t + turn.endpoint_ms / 1000
        loop = asyncio.get_running_loop()
        self._commit_timer = loop.call_later(max(0.0, deadline - now()), self._fire_commit, turn, seg)
        speech_ms = (turn.speech_end_t - turn.speech_start_t) * 1000
        if self.cfg.turn.prefetch and normalize(full) and speech_ms >= self.cfg.turn.min_utterance_ms:
            turn.spec_attempts += 1
            self.spec = self._make_job(turn, full, held=True)
            self.spec.start()

    def _endpoint_ms(self, text: str) -> int:
        words = normalize(text).split()
        if words and words[-1] in INCOMPLETE:
            return self.cfg.turn.endpoint_long_ms
        return self.cfg.turn.endpoint_ms

    def _fire_commit(self, turn: TurnRecord, seg: int) -> None:
        self._commit_timer = None
        if seg == self._seg and turn is self.turn:
            self.tasks.spawn(self._commit(turn), name=f"commit-{turn.turn_id}")

    # ------------------------------------------------------------------ commit
    async def _commit(self, turn: TurnRecord) -> None:
        self.turn = None
        turn.commit_t = now()
        text = await self.asr.finish()
        text = f"{self._carry} {text}".strip()
        job, self.spec = self.spec, None
        if self.turn is not None:          # user started a new utterance while we finalised
            self._carry = text
            if job is not None:
                job.cancel("superseded")
            return
        self._carry = ""
        speech_ms = (turn.speech_end_t - turn.speech_start_t) * 1000
        if not normalize(text) or speech_ms < self.cfg.turn.min_utterance_ms:
            if job is not None:
                job.cancel("empty")
            self._set_state("listening" if not self.output.is_playing() else self.state)
            return

        turn.user_text = text
        turn.visual_question = is_visual(text)
        if job is not None and not job.cancelled and normalize(job.user_text) == normalize(text):
            turn.speculation = "hit"
        else:
            if job is not None:
                job.cancel("transcript_changed")
            turn.speculation = "miss" if turn.spec_attempts else "off"
            job = self._make_job(turn, text, held=False)
            job.start()

        self._turn_of[job.id] = turn
        self.active = job
        self._set_state("thinking")
        self.bus.publish(UserTurn(turn_id=turn.turn_id, text=text))
        job.commit()
        self.tasks.spawn(self._report_first_audio(job, turn))

    async def _report_first_audio(self, job: ResponseJob, turn: TurnRecord) -> None:
        # Published once the answer itself is audible, so turns that opened with an
        # acknowledgement report both numbers (ttfab_ms = the ack, answer_audio_ms).
        first = asyncio.ensure_future(job.answer_audio.wait())
        done = asyncio.ensure_future(job.finished.wait())
        await asyncio.wait({first, done}, return_when=asyncio.FIRST_COMPLETED)
        first.cancel()
        done.cancel()
        if job.timing.first_audio_sent is not None:
            summary = turn.summary(job.id, job.timing)
            self.bus.publish(Metrics(kind="turn", data=summary))
            log.info("turn %d ttfab=%sms answer=%sms (commit=%s asr=%s wait=%s llm_ttft=%s chunk=%s tts=%s) "
                     "spec=%s: %r", turn.turn_id, summary["ttfab_ms"], summary["answer_audio_ms"],
                     summary["commit_ms"], summary["asr_ms"], summary["visual_wait_ms"], summary["llm_ttft_ms"],
                     summary["first_chunk_ms"], summary["tts_first_ms"], turn.speculation, turn.user_text)

    # ------------------------------------------------------------------ jobs
    def _make_job(self, turn: TurnRecord, text: str, held: bool) -> ResponseJob:
        return ResponseJob(next(self._rids), text, self._build_request, self.llm, self.tts, self.cfg.tts,
                           self.output, self.bus, held=held, on_finish=self._on_job_finished)

    async def _build_request(self, job: ResponseJob) -> LLMRequest:
        vcfg = self.cfg.vision
        vision = self.vision
        visual_q = is_visual(job.user_text)
        t0 = now()
        must_describe = vcfg.mode == "caption" or (vcfg.mode == "hybrid" and not self.llm.supports_images)
        if visual_q and must_describe and vision.view_pending():
            # The scene changed moments ago and the question is about it: a stale
            # description would give a confidently wrong answer, so wait (bounded) -
            # and if that takes more than a moment, say so, like a person would.
            waiter = asyncio.ensure_future(vision.wait_view(self.cfg.turn.visual_wait_ms / 1000))
            try:
                ack_after = self.cfg.turn.ack_after_ms
                done, _ = await asyncio.wait({waiter}, timeout=ack_after / 1000 if ack_after >= 0 else None)
                if not done:
                    job.timing.ack_text = ACKS[job.id % len(ACKS)]
                    job.say(job.timing.ack_text)
                await waiter
            finally:
                waiter.cancel()
        elif not visual_q:
            vision.captioner.preempt()                  # free the GPU for the reply
        job.timing.visual_wait_ms = (now() - t0) * 1000
        vision.captioner.hold()
        job._holds_captioner = True
        ctx = vision.context(visual_question=visual_q)
        content = user_message(job.user_text, ctx.text)
        job.user_content = content
        job.timing.visual_tokens = ctx.tokens
        job.timing.images = len(ctx.images) if self.llm.supports_images else 0
        job.timing.caption_ready = ctx.latest_captioned
        job.timing.camera_log = ctx.text
        return LLMRequest(
            system=self.conversation.system,
            messages=self.conversation.messages(content),
            images=ctx.images if self.llm.supports_images else [],
            max_tokens=self.cfg.llm.max_tokens,
            temperature=self.cfg.llm.temperature,
        )

    def _on_job_finished(self, job: ResponseJob) -> None:
        if getattr(job, "_holds_captioner", False):
            job._holds_captioner = False
            self.vision.captioner.release()
        turn = self._turn_of.pop(job.id, None)
        if turn is not None:
            self.metrics.record("turn", turn.summary(job.id, job.timing, job.text))
        if job is not self.active:
            return
        if job.error:
            self.bus.publish(Metrics(kind="error", data={"message": f"response failed: {job.error}"}))
            self.active = None
            self._set_state("listening")
            return
        if job.cancelled:
            return
        self.conversation.add(job.user_content, job.text.strip())
        # Back to listening when the client has played everything (or a bit after we think it has).
        remaining = self.output.remaining_ms()
        if job.timing.first_audio_sent is None or remaining <= 0:
            self._back_to_listening(job)
        else:
            loop = asyncio.get_running_loop()
            self._drain_timer = loop.call_later(remaining / 1000 + 0.6, self._back_to_listening, job)

    def _back_to_listening(self, job: ResponseJob) -> None:
        if self.active is job:
            self.active = None
            if self._drain_timer is not None:
                self._drain_timer.cancel()
                self._drain_timer = None
            if self.state in ("speaking", "thinking"):
                self._set_state("listening")

    def on_audio_out(self, ev: ResponseAudio) -> None:
        if self.active is not None and ev.response_id == self.active.id and self.state == "thinking":
            self._set_state("speaking")

    # ------------------------------------------------------------------ barge-in
    def _barge_in(self, ev: SpeechStarted) -> None:
        job = self.active
        assert job is not None
        self.active = None
        if self._drain_timer is not None:
            self._drain_timer.cancel()
            self._drain_timer = None
        audible = job.timing.first_audio_sent is not None
        played = self.output.position_ms() if audible else 0.0
        job.cancel("barge_in")
        heard = self.output.stop(job.id, "barge_in")    # -> `interrupt` to the client
        t_cancel = now()
        self.vad.agent_speaking = False
        if audible:
            self.conversation.add(job.user_content, heard, interrupted=True)
        else:
            # nothing was said yet: treat the new speech as a continuation of the old turn
            self._carry = f"{self._carry} {job.user_text}".strip()
        rec = BargeInRecord(job.id, ev.onset_t, ev.t, t_cancel, played, heard)
        pending = _PendingBargeIn(rec)
        self._bargeins[job.id] = pending
        log.info("barge-in on response %d: detect=%.0fms cancel=%.0fms heard=%r", job.id,
                 (ev.t - ev.onset_t) * 1000, (t_cancel - ev.onset_t) * 1000, heard[:60])
        self.tasks.spawn(self._finish_bargein(job, pending, audible))

    async def _finish_bargein(self, job: ResponseJob, pending: _PendingBargeIn, audible: bool) -> None:
        await job.finished.wait()
        pending.record.job_stopped_t = job.timing.done
        if audible:
            try:
                await asyncio.wait_for(pending.ack.wait(), 1.5)
            except asyncio.TimeoutError:
                pass
        self._bargeins.pop(job.id, None)
        data = pending.record.summary()
        data["audible"] = audible
        self.metrics.record("bargein", data)
        self.bus.publish(Metrics(kind="bargein", data=data))

    # ------------------------------------------------------------------ client reports
    def on_client_playback(self, ev: ClientPlayback) -> None:
        if ev.kind == "stopped":
            pending = self._bargeins.get(ev.response_id)
            if pending is not None:
                pending.record.client_ack_t = ev.t
                pending.record.client_played_ms = ev.played_ms
                pending.ack.set()
        elif ev.kind == "drained":
            self.output.mark_drained(ev.response_id)
            if self.active is not None and self.active.id == ev.response_id and not self.active.running:
                self._back_to_listening(self.active)

    # ------------------------------------------------------------------ text input / control
    def submit_text(self, text: str) -> None:
        """Typed input (debug / accessibility): behaves like a committed spoken turn."""
        if self.active is not None:
            fake = SpeechStarted(onset_sample=0, onset_t=now(), during_agent=True)
            self._barge_in(fake)
        turn = TurnRecord(turn_id=next(self._turn_ids), speech_start_t=now())
        turn.speech_end_t = turn.vad_stop_t = turn.asr_done_t = turn.commit_t = now()
        turn.user_text = text
        turn.visual_question = is_visual(text)
        job = self._make_job(turn, text, held=False)
        self._turn_of[job.id] = turn
        self.active = job
        job.start()
        self._set_state("thinking")
        self.bus.publish(UserTurn(turn_id=turn.turn_id, text=text))
        self.tasks.spawn(self._report_first_audio(job, turn))

    def shutdown(self) -> None:
        for job in (self.spec, self.active):
            if job is not None:
                job.cancel("disconnect")
        self.spec = self.active = None
        self.turn = None
        if self._commit_timer is not None:
            self._commit_timer.cancel()
        if self._drain_timer is not None:
            self._drain_timer.cancel()
        self.asr.cancel()
