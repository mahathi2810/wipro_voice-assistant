"""Latency bookkeeping for turns and barge-ins.

All timestamps are `util.now()` (perf_counter) on the server. The headline
number, TTFAB, is measured from the *estimated end of the user's speech*
(last voiced sample, mapped to the server clock - see audio.vad.AudioTimeline)
to the moment the first agent audio packet is handed to the socket.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _ms(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round((b - a) * 1000, 1)


@dataclass
class JobTiming:
    created: float
    request_ready: float | None = None
    llm_request: float | None = None
    llm_first_token: float | None = None
    first_chunk: float | None = None
    tts_first_audio: float | None = None
    first_audio_sent: float | None = None
    llm_done: float | None = None
    done: float | None = None
    visual_wait_ms: float = 0.0
    visual_tokens: int = 0
    images: int = 0
    caption_ready: bool = True
    first_chunk_text: str = ""
    ack_text: str = ""                  # spoken while waiting for the camera ("Let me take a look.")
    answer_first_audio: float | None = None   # first audio of the model's own answer
    camera_log: str = ""
    prompt_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class TurnRecord:
    turn_id: int
    speech_start_t: float
    speech_end_t: float | None = None
    vad_stop_t: float | None = None
    asr_done_t: float | None = None
    commit_t: float | None = None
    endpoint_ms: int = 0
    user_text: str = ""
    visual_question: bool = False
    speculation: str = "off"          # hit | miss | off
    spec_attempts: int = 0
    pauses: int = 0

    def summary(self, job_id: int | None, jt: JobTiming | None, assistant_text: str = "") -> dict:
        d: dict = {
            "turn_id": self.turn_id,
            "response_id": job_id,
            "wall_time": time.time(),
            "user_text": self.user_text,
            "assistant_text": assistant_text,
            "visual_question": self.visual_question,
            "speculation": self.speculation,
            "spec_attempts": self.spec_attempts,
            "endpoint_ms": self.endpoint_ms,
            "speech_ms": _ms(self.speech_start_t, self.speech_end_t),
            "vad_stop_ms": _ms(self.speech_end_t, self.vad_stop_t),
            "commit_ms": _ms(self.speech_end_t, self.commit_t),
            "asr_ms": _ms(self.vad_stop_t, self.asr_done_t),
        }
        if jt is not None:
            d.update({
                "ttfab_ms": _ms(self.speech_end_t, jt.first_audio_sent),
                "audio_ready_ms": _ms(self.speech_end_t, jt.tts_first_audio),
                "visual_wait_ms": round(jt.visual_wait_ms, 1),
                "llm_ttft_ms": _ms(jt.llm_request, jt.llm_first_token),
                "first_chunk_ms": _ms(jt.llm_first_token, jt.first_chunk),
                "tts_first_ms": _ms(jt.first_chunk, jt.tts_first_audio),
                "held_for_commit_ms": _ms(jt.tts_first_audio, jt.first_audio_sent),
                "pipeline_ms": _ms(jt.created, jt.tts_first_audio),
                "llm_total_ms": _ms(jt.llm_request, jt.llm_done),
                "visual_tokens": jt.visual_tokens,
                "images": jt.images,
                "caption_ready": jt.caption_ready,
                "first_chunk_text": jt.first_chunk_text,
                "ack_text": jt.ack_text,
                # with an acknowledgement, TTFAB is the ack; this is when the grounded answer started
                "answer_audio_ms": _ms(self.speech_end_t, max(jt.answer_first_audio, jt.first_audio_sent)
                                       if jt.answer_first_audio and jt.first_audio_sent else None),
                "camera_log": jt.camera_log,
                "prompt_tokens": jt.prompt_tokens,
                "output_tokens": jt.output_tokens,
                # every milestone relative to the end of the user's speech
                "timeline": {
                    "vad_stop": _ms(self.speech_end_t, self.vad_stop_t),
                    "asr_done": _ms(self.speech_end_t, self.asr_done_t),
                    "llm_request": _ms(self.speech_end_t, jt.llm_request),
                    "llm_first_token": _ms(self.speech_end_t, jt.llm_first_token),
                    "first_chunk": _ms(self.speech_end_t, jt.first_chunk),
                    "audio_ready": _ms(self.speech_end_t, jt.tts_first_audio),
                    "commit": _ms(self.speech_end_t, self.commit_t),
                    "first_audio": _ms(self.speech_end_t, jt.first_audio_sent),
                },
            })
        return d


@dataclass
class BargeInRecord:
    response_id: int
    onset_t: float
    detect_t: float
    cancel_t: float
    played_ms: float
    heard_text: str
    job_stopped_t: float | None = None
    client_ack_t: float | None = None
    client_played_ms: float | None = None

    def summary(self) -> dict:
        return {
            "response_id": self.response_id,
            "wall_time": time.time(),
            "detect_ms": _ms(self.onset_t, self.detect_t),        # speech onset -> VAD fires
            "cancel_ms": _ms(self.onset_t, self.cancel_t),        # ... -> interrupt sent, generation cancelled
            "generation_stopped_ms": _ms(self.onset_t, self.job_stopped_t),
            "client_stop_ms": _ms(self.onset_t, self.client_ack_t),  # ... -> client confirmed playback stopped
            "played_ms": round(self.played_ms),
            "heard_text": self.heard_text,
        }


class MetricsLog:
    """Per-session JSONL log plus in-memory lists for the /api/metrics summary."""

    def __init__(self, session_id: str, root: str | Path) -> None:
        self.session_id = session_id
        self.dir = Path(root)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{session_id[:8]}.jsonl"
        self.turns: list[dict] = []
        self.bargeins: list[dict] = []

    def record(self, kind: str, data: dict) -> None:
        if kind == "turn":
            self.turns.append(data)
        elif kind == "bargein":
            self.bargeins.append(data)
        with self.path.open("a") as f:
            f.write(json.dumps({"kind": kind, "session": self.session_id, **data}) + "\n")


def describe(values: list[float]) -> dict:
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": int(len(v)),
        "mean": round(float(v.mean()), 1),
        "p50": round(float(np.percentile(v, 50)), 1),
        "p90": round(float(np.percentile(v, 90)), 1),
        "p95": round(float(np.percentile(v, 95)), 1),
        "min": round(float(v.min()), 1),
        "max": round(float(v.max()), 1),
    }


def aggregate(turns: list[dict], bargeins: list[dict]) -> dict:
    keys = ["ttfab_ms", "commit_ms", "asr_ms", "llm_ttft_ms", "first_chunk_ms", "tts_first_ms",
            "audio_ready_ms", "visual_wait_ms"]
    out = {k: describe([t.get(k) for t in turns]) for k in keys}
    spec = [t["speculation"] for t in turns if t.get("speculation") in ("hit", "miss")]
    out["speculation_hit_rate"] = round(spec.count("hit") / len(spec), 3) if spec else None
    out["bargein"] = {k: describe([b.get(k) for b in bargeins])
                      for k in ("detect_ms", "cancel_ms", "generation_stopped_ms", "client_stop_ms")}
    return out
