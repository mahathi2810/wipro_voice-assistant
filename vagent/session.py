"""One conversation: wires the pipeline stages together on a private event bus.

    transport ─► AudioFrame ─► VadSegmenter ─► SpeechStarted/Stopped ─┐
              │            └─► ASRWorker ─► Transcript                ├─► TurnManager ─► ResponseJob
              └► VideoFrame ─► VisionPipeline ─► Keyframe/Caption ────┘        │
                                                                               ▼
    transport ◄── Outbox ◄── (every outbound event) ◄────────────────── AudioOutput

The session outlives a single WebSocket: if the browser reconnects with the
same session id within `session_ttl_s`, the conversation and visual memory are
still there.
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque

import numpy as np

from . import protocol as P
from .asr import ASRWorker
from .audio.vad import AudioTimeline, VadSegmenter
from .config import Settings
from .engines import Engines
from .events import (AgentState, AudioFrame, ClientPlayback, EventBus, Interrupt, KeyframeAdded,
                     KeyframeCaptioned, Metrics, ResponseAudio, ResponseDone, ResponseText, SpeechStarted,
                     SpeechStopped, Transcript, UserTurn, VadLevel, VideoFrame, VideoRate)
from .pipeline.conversation import Conversation, system_prompt
from .pipeline.metrics import MetricsLog
from .pipeline.output import AudioOutput
from .pipeline.turns import TurnManager
from .util import TaskGroup, now
from .vision.pipeline import VisionPipeline

log = logging.getLogger("vagent.session")


class Outbox:
    """Outbound queue with one twist: an interrupt jumps the queue and drops the
    not-yet-sent audio of the response it cancels."""

    def __init__(self) -> None:
        self._q: deque = deque()
        self._ready = asyncio.Event()

    def put(self, item) -> None:
        self._q.append(item)
        self._ready.set()

    def interrupt(self, response_id: int, text: str) -> None:
        self._q = deque(x for x in self._q if not (isinstance(x, tuple) and x[0] == response_id))
        self._q.appendleft(text)
        self._ready.set()

    async def get(self):
        while not self._q:
            self._ready.clear()
            await self._ready.wait()
        item = self._q.popleft()
        return item[1] if isinstance(item, tuple) else item

    def __len__(self) -> int:
        return len(self._q)


class Session:
    def __init__(self, sid: str, settings: Settings, engines: Engines) -> None:
        self.id = sid
        self.settings = settings
        self.bus = EventBus(sid)
        self.tasks = TaskGroup(sid)
        self.timeline = AudioTimeline()

        self.vad = VadSegmenter(settings.vad, engines.vad_scorer(), self.bus, self.timeline)
        self.bus.subscribe(AudioFrame, self.vad.on_audio)
        self.asr = ASRWorker(engines.asr, settings.asr, self.bus)
        self.vision = VisionPipeline(settings.vision, self.bus, engines.vision_llm, self.tasks, engines.token_backend)
        self.output = AudioOutput(self.bus)
        self.conversation = Conversation(system_prompt(settings.assistant_name), settings.llm.history_tokens)
        self.metrics = MetricsLog(sid, settings.metrics_dir)
        self.turns = TurnManager(settings=settings, bus=self.bus, vad=self.vad, asr=self.asr, vision=self.vision,
                                 llm=engines.llm, tts=engines.tts, output=self.output,
                                 conversation=self.conversation, metrics=self.metrics, tasks=self.tasks)
        self.bus.subscribe_all(self._to_client)

        self.outbox: Outbox | None = None
        self.samples_in = 0
        self.audio_packets = 0
        self.video_packets = 0
        self.audio_gaps = 0
        self._audio_seq: int | None = None
        self.client: dict = {}
        self.connected_at = now()
        self.last_seen = now()
        self.tasks.spawn(self._stats_loop(), name="stats")

    # -- transport attach/detach --------------------------------------------
    def attach(self) -> Outbox:
        self.outbox = Outbox()
        self.last_seen = now()
        return self.outbox

    def detach(self) -> None:
        """Socket gone: stop talking, keep the conversation for a reconnect."""
        self.outbox = None
        self.turns.shutdown()
        self.last_seen = now()

    async def close(self) -> None:
        self.turns.shutdown()
        await self.tasks.cancel_all()
        self.asr.close()

    # -- inbound -------------------------------------------------------------
    def handle_media(self, pkt: P.MediaPacket) -> None:
        arrival = now()
        self.last_seen = arrival
        if pkt.kind == P.AUDIO_IN:
            if self._audio_seq is not None and pkt.seq != (self._audio_seq + 1) & 0xFFFFFFFF:
                self.audio_gaps += 1
            self._audio_seq = pkt.seq
            pcm = np.frombuffer(pkt.payload, dtype=np.int16)
            self.timeline.append(pcm, arrival)
            self.bus.publish(AudioFrame(pcm=pcm, start_sample=self.samples_in, arrival=arrival, t=arrival))
            self.samples_in += len(pcm)
            self.audio_packets += 1
        elif pkt.kind == P.VIDEO_IN:
            self.video_packets += 1
            self.bus.publish(VideoFrame(jpeg=pkt.payload, seq=pkt.seq, arrival=arrival, t=arrival))

    def handle_control(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "hello":
            self.client = msg
            if int(msg.get("sample_rate", P.SAMPLE_RATE)) != P.SAMPLE_RATE:
                self._send({"type": "error", "message": f"audio must be {P.SAMPLE_RATE} Hz PCM16"})
        elif kind == "ping":
            self._send({"type": "pong", "t": msg.get("t"), "server_t": now()})
        elif kind == "playback":
            self.bus.publish(ClientPlayback(kind=msg.get("event", ""), response_id=int(msg.get("response_id", -1)),
                                            played_ms=float(msg.get("played_ms", 0.0))))
        elif kind == "text":
            text = str(msg.get("text", "")).strip()
            if text:
                self.turns.submit_text(text)
        elif kind == "reset":
            self.conversation.clear()
            self._send({"type": "reset.done"})
        elif kind == "stats":
            self._send({"type": "stats", "data": self.stats()})

    # -- outbound ------------------------------------------------------------
    def _send(self, msg: dict) -> None:
        if self.outbox is not None:
            self.outbox.put(P.dumps(msg))

    def _to_client(self, ev) -> None:
        box = self.outbox
        if box is None:
            return
        if isinstance(ev, ResponseAudio):
            box.put((ev.response_id, P.encode_audio_out(ev.response_id, ev.seq, ev.sample_rate, ev.pcm)))
            return
        if isinstance(ev, Interrupt):
            box.interrupt(ev.response_id, P.dumps({"type": "interrupt", "response_id": ev.response_id,
                                                   "reason": ev.reason}))
            return
        msg = _serialize(ev)
        if msg is not None:
            box.put(P.dumps(msg))

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(2.0)
            if self.outbox is not None:
                self._send({"type": "stats", "data": self.stats()})

    def stats(self) -> dict:
        up = max(1e-6, now() - self.connected_at)
        return {
            "audio_packets": self.audio_packets,
            "audio_gaps": self.audio_gaps,
            "audio_s": round(self.samples_in / P.SAMPLE_RATE, 1),
            "video_packets": self.video_packets,
            "uptime_s": round(up, 1),
            "outbox": len(self.outbox) if self.outbox else 0,
            "state": self.turns.state,
            "vision": self.vision.stats(),
            "turns": len(self.metrics.turns),
            "bargeins": len(self.metrics.bargeins),
        }


def _serialize(ev) -> dict | None:
    if isinstance(ev, AgentState):
        return {"type": "state", "state": ev.state}
    if isinstance(ev, VadLevel):
        return {"type": "vad", "p": round(ev.prob, 2), "speaking": ev.speaking}
    if isinstance(ev, SpeechStarted):
        return {"type": "speech", "event": "start", "barge_in": ev.during_agent}
    if isinstance(ev, SpeechStopped):
        return {"type": "speech", "event": "stop", "speech_ms": round(ev.speech_ms)}
    if isinstance(ev, Transcript):
        return {"type": "transcript", "text": ev.text, "final": ev.final, "utterance_id": ev.utterance_id}
    if isinstance(ev, UserTurn):
        return {"type": "user_turn", "turn_id": ev.turn_id, "text": ev.text}
    if isinstance(ev, ResponseText):
        return {"type": "response.text", "response_id": ev.response_id, "delta": ev.delta}
    if isinstance(ev, ResponseDone):
        return {"type": "response.done", "response_id": ev.response_id, "text": ev.text,
                "cancelled": ev.cancelled, "reason": ev.reason}
    if isinstance(ev, Metrics):
        return {"type": "metrics", "kind": ev.kind, "data": ev.data}
    if isinstance(ev, KeyframeAdded):
        kf = ev.keyframe
        return {"type": "keyframe", "id": kf.id, "reason": kf.reason, "change": round(kf.change, 3),
                "thumb": kf.thumb_url, "width": kf.width, "height": kf.height}
    if isinstance(ev, KeyframeCaptioned):
        return {"type": "caption", "id": ev.keyframe_id, "text": ev.caption, "ms": round(ev.latency_ms),
                "reused": ev.reused}
    if isinstance(ev, VideoRate):
        return {"type": "video.rate", "fps": ev.fps, "reason": ev.reason}
    return None
