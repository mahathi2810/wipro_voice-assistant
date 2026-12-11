"""Typed events and the in-process event bus that connects the pipeline stages.

Every stage (ingestion, VAD, ASR, vision, turn-taking, response generation,
audio rendering, transport) only talks to the others through these events, so
each one can be tested, swapped or profiled in isolation.

Dispatch is synchronous and in-loop: `publish()` calls each handler right away.
Handlers must therefore be cheap - typically they update a bit of state or put
the event on the stage's own asyncio.Queue. That keeps the hop between stages
at a few microseconds, which matters when the latency budget is 500 ms.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .util import now

log = logging.getLogger("vagent.bus")


@dataclass(slots=True)
class Event:
    t: float = field(default_factory=now, kw_only=True)


# ---------------------------------------------------------------- ingestion
@dataclass(slots=True)
class AudioFrame(Event):
    """PCM16 mono 16 kHz audio exactly as received from the client."""

    pcm: np.ndarray
    start_sample: int          # index of pcm[0] in the session's audio timeline
    arrival: float             # server clock when the packet arrived


@dataclass(slots=True)
class VideoFrame(Event):
    jpeg: bytes
    seq: int
    arrival: float


# ---------------------------------------------------------------- VAD
@dataclass(slots=True)
class SpeechStarted(Event):
    onset_sample: int
    onset_t: float             # server-clock estimate of when the speech actually began
    during_agent: bool         # agent was talking -> candidate barge-in


@dataclass(slots=True)
class SpeechStopped(Event):
    end_sample: int
    end_t: float               # server-clock estimate of the last voiced sample
    speech_ms: float


@dataclass(slots=True)
class VadLevel(Event):
    prob: float
    speaking: bool


# ---------------------------------------------------------------- ASR
@dataclass(slots=True)
class Transcript(Event):
    text: str
    final: bool
    utterance_id: int


# ---------------------------------------------------------------- vision
@dataclass(slots=True)
class KeyframeAdded(Event):
    keyframe: Any              # vision.memory.Keyframe


@dataclass(slots=True)
class KeyframeCaptioned(Event):
    keyframe_id: int
    caption: str
    latency_ms: float
    reused: bool


@dataclass(slots=True)
class VideoRate(Event):
    fps: float
    reason: str


# ---------------------------------------------------------------- turn / response
@dataclass(slots=True)
class AgentState(Event):
    state: str                 # listening | user_speaking | thinking | speaking
    prev: str


@dataclass(slots=True)
class UserTurn(Event):
    turn_id: int
    text: str


@dataclass(slots=True)
class ResponseText(Event):
    response_id: int
    delta: str


@dataclass(slots=True)
class ResponseAudio(Event):
    response_id: int
    seq: int
    pcm: bytes                 # PCM16 mono
    sample_rate: int
    duration_ms: float


@dataclass(slots=True)
class ResponseDone(Event):
    response_id: int
    text: str
    cancelled: bool
    reason: str = ""


@dataclass(slots=True)
class Interrupt(Event):
    response_id: int
    reason: str


@dataclass(slots=True)
class Metrics(Event):
    kind: str                  # turn | bargein | stats
    data: dict


@dataclass(slots=True)
class ClientPlayback(Event):
    """Client-side playback report: started / stopped (after interrupt) / drained."""

    kind: str
    response_id: int
    played_ms: float


Handler = Callable[[Any], Any]


class EventBus:
    def __init__(self, name: str = "") -> None:
        self.name = name
        self._handlers: dict[type, list[Handler]] = defaultdict(list)
        self._wildcard: list[Handler] = []
        self._pending: set[asyncio.Task] = set()

    def subscribe(self, etype: type, handler: Handler) -> Callable[[], None]:
        self._handlers[etype].append(handler)
        return lambda: self._handlers[etype].remove(handler)

    def subscribe_all(self, handler: Handler) -> Callable[[], None]:
        self._wildcard.append(handler)
        return lambda: self._wildcard.remove(handler)

    def publish(self, event: Event) -> None:
        for h in tuple(self._handlers.get(type(event), ())):
            self._dispatch(h, event)
        for h in tuple(self._wildcard):
            self._dispatch(h, event)

    def _dispatch(self, handler: Handler, event: Event) -> None:
        try:
            result = handler(event)
            if inspect.isawaitable(result):
                task = asyncio.ensure_future(result)
                self._pending.add(task)
                task.add_done_callback(self._pending.discard)
        except Exception:  # a broken subscriber must never take the pipeline down
            log.exception("handler %r failed on %s", handler, type(event).__name__)
