"""Audio rendering: the server-side model of what the client is playing.

The client plays chunks back-to-back as they arrive, so the server can track
the playback position from the time the first chunk of a response left. That
is what lets a barge-in record exactly what the user heard (the conversation
history keeps only that part), and lets the VAD switch to stricter barge-in
thresholds only while the agent is audible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..events import EventBus, Interrupt, ResponseAudio
from ..util import now

PACKET_MS = 200            # audio is split into packets of at most this length


@dataclass
class _Segment:
    text: str
    start_ms: float
    end_ms: float


@dataclass
class _Playback:
    response_id: int
    first_sent_t: float | None = None
    sent_ms: float = 0.0
    seq: int = 0
    segments: list[_Segment] = field(default_factory=list)
    drained: bool = False
    stopped: bool = False


class AudioOutput:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.current: _Playback | None = None
        self.cancelled: set[int] = set()

    def play(self, response_id: int, pcm: np.ndarray, sample_rate: int, text: str) -> float:
        """Send one synthesised piece. Returns the send time of its first packet."""
        if response_id in self.cancelled:
            return now()
        pb = self.current
        if pb is None or pb.response_id != response_id:
            pb = self.current = _Playback(response_id)
        t = now()
        if pb.first_sent_t is None:
            pb.first_sent_t = t
        start_ms = pb.sent_ms
        step = int(sample_rate * PACKET_MS / 1000)
        for i in range(0, len(pcm), step):
            part = pcm[i:i + step]
            dur = len(part) * 1000 / sample_rate
            self.bus.publish(ResponseAudio(response_id=response_id, seq=pb.seq, pcm=part.tobytes(),
                                           sample_rate=sample_rate, duration_ms=dur))
            pb.seq += 1
            pb.sent_ms += dur
        if not text and pb.segments:          # continuation of the previous piece
            pb.segments[-1].end_ms = pb.sent_ms
        else:
            pb.segments.append(_Segment(text, start_ms, pb.sent_ms))
        return t

    def position_ms(self, t: float | None = None) -> float:
        pb = self.current
        if pb is None or pb.first_sent_t is None:
            return 0.0
        return min(pb.sent_ms, ((t or now()) - pb.first_sent_t) * 1000)

    def remaining_ms(self, t: float | None = None) -> float:
        pb = self.current
        if pb is None or pb.first_sent_t is None or pb.drained or pb.stopped:
            return 0.0
        return max(0.0, pb.sent_ms - self.position_ms(t))

    def is_playing(self, t: float | None = None) -> bool:
        return self.remaining_ms(t) > 0

    def heard_text(self, t: float | None = None) -> str:
        """Text the user actually heard up to now (word-level estimate)."""
        pb = self.current
        if pb is None:
            return ""
        pos = self.position_ms(t)
        words: list[str] = []
        for seg in pb.segments:
            if seg.end_ms <= pos:
                words += seg.text.split()
            elif seg.start_ms < pos:
                seg_words = seg.text.split()
                frac = (pos - seg.start_ms) / max(1.0, seg.end_ms - seg.start_ms)
                words += seg_words[: int(len(seg_words) * frac)]
        return " ".join(words)

    def stop(self, response_id: int, reason: str) -> str:
        """Tell the client to drop everything queued for this response."""
        heard = self.heard_text() if self.current and self.current.response_id == response_id else ""
        self.cancelled.add(response_id)
        if self.current and self.current.response_id == response_id:
            self.current.stopped = True
        self.bus.publish(Interrupt(response_id=response_id, reason=reason))
        return heard

    def mark_drained(self, response_id: int) -> None:
        if self.current and self.current.response_id == response_id:
            self.current.drained = True
