"""Headless client that behaves like the browser, for benchmarks and the demo.

* streams 'microphone' audio in real time (20 ms PCM16 frames, drift-free
  pacing), injecting recorded utterances on request and low-level noise
  otherwise;
* streams a SyntheticCamera at whatever frame rate the server asks for;
* emulates the browser player: plays received audio on a virtual timeline,
  reports `started` / `drained`, and on `interrupt` drops the queue and
  reports `stopped` with how much was played;
* optionally leaks that playback back into the microphone (`echo_db`), as the
  residual a browser's echo canceller leaves on laptop speakers.

Every send and receive is time-stamped on this process's clock, so latencies
measured here include the network hop and are independent of the server's
own bookkeeping.
"""
from __future__ import annotations

import asyncio
import json
import time
import wave
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import websockets

from vagent import protocol as P

from .scenes import SyntheticCamera

ASSETS = Path(__file__).resolve().parent / "assets" / "speech"
FRAME = 320  # 20 ms at 16 kHz


def load_wav(path: str | Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()


def load_manifest() -> dict[str, dict]:
    items = json.loads((ASSETS / "manifest.json").read_text())
    for it in items:
        it["pcm"] = load_wav(ASSETS / it["file"])
    return {it["id"]: it for it in items}


@dataclass
class Utterance:
    pcm: np.ndarray
    label: str = ""
    started: asyncio.Future | None = None     # capture time of the first speech sample
    ended: asyncio.Future | None = None       # capture time of the last speech sample


@dataclass
class Reply:
    response_id: int
    first_packet_t: float
    packets: int = 0
    audio_ms: float = 0.0
    play_start: float = 0.0
    play_end: float = 0.0
    interrupted_t: float | None = None
    late_packets: int = 0                  # packets that arrived after the interrupt
    chunks: list[tuple[float, bytes, int]] = field(default_factory=list)   # (arrival, pcm, sr) when recording


class SimClient:
    def __init__(self, url: str = "ws://127.0.0.1:8000/ws", camera: SyntheticCamera | None = None,
                 noise_dbfs: float = -65.0, record: bool = False, seed: int = 0,
                 echo_db: float | None = None) -> None:
        self.url = url
        self.camera = camera
        self.record = record
        self.rng = np.random.default_rng(seed)
        self.noise = 32768 * 10 ** (noise_dbfs / 20)
        self.ws = None
        self.t0 = 0.0
        self.fps = 2.0
        self._queue: list[Utterance] = []
        self._cur: Utterance | None = None
        self._cur_pos = 0
        self._tasks: list[asyncio.Task] = []
        self.replies: dict[int, Reply] = {}
        self.messages: list[tuple[float, dict]] = []
        self.listeners: list[tuple[callable, asyncio.Future]] = []
        self.ready: dict = {}
        self.mic_log: list[tuple[float, np.ndarray]] = []       # (send time, frame) when recording
        self.video_log: list[tuple[float, bytes]] = []
        self.audio_seq = 0
        self.video_seq = 0
        self.counts = defaultdict(int)
        self.echo_gain = None if echo_db is None else 10 ** (echo_db / 20)
        self._echo: list[tuple[float, np.ndarray, int]] = []     # (play start perf time, pcm @16k, response id)

    # -- lifecycle -----------------------------------------------------------
    async def __aenter__(self) -> "SimClient":
        self.ws = await websockets.connect(self.url, max_size=8 * 1024 * 1024)
        self.ready = json.loads(await self.ws.recv())
        await self.ws.send(json.dumps({"type": "hello", "client": "sim", "sample_rate": 16000}))
        self.t0 = time.perf_counter()
        self._tasks = [asyncio.create_task(self._recv()), asyncio.create_task(self._audio_pump())]
        if self.camera is not None:
            self._tasks.append(asyncio.create_task(self._video_pump()))
        return self

    async def __aexit__(self, *exc) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.ws.close()

    def now(self) -> float:
        return time.perf_counter() - self.t0

    # -- microphone ------------------------------------------------------------
    def say(self, pcm: np.ndarray, label: str = "") -> Utterance:
        loop = asyncio.get_running_loop()
        u = Utterance(pcm, label, loop.create_future(), loop.create_future())
        self._queue.append(u)
        return u

    async def _audio_pump(self) -> None:
        n = 0
        start = time.perf_counter()
        while True:
            frame = (self.rng.standard_normal(FRAME) * self.noise).astype(np.float32)
            speech_first = speech_last = None
            if self._cur is None and self._queue:
                self._cur, self._cur_pos = self._queue.pop(0), 0
            if self._cur is not None:
                u = self._cur
                seg = u.pcm[self._cur_pos:self._cur_pos + FRAME].astype(np.float32)
                frame[: len(seg)] += seg
                if self._cur_pos == 0:
                    speech_first = 0
                self._cur_pos += len(seg)
                if self._cur_pos >= len(u.pcm):
                    speech_last = len(seg)
            # pace: frame n covers [n*20ms, (n+1)*20ms) and is sent when complete
            target = start + (n + 1) * FRAME / 16000
            if self._echo:
                self._mix_echo(frame, target - FRAME / 16000)
            pcm = np.clip(frame, -32768, 32767).astype(np.int16)
            delay = target - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            sent = time.perf_counter()
            await self.ws.send(P.encode_media(P.AUDIO_IN, self.audio_seq, sent * 1000, pcm.tobytes()))
            self.audio_seq += 1
            if self.record:
                self.mic_log.append((sent - self.t0, pcm))
            u = self._cur
            if u is not None:
                if speech_first is not None and not u.started.done():
                    u.started.set_result(sent - FRAME / 16000)
                if speech_last is not None:
                    u.ended.set_result(sent - (FRAME - speech_last) / 16000)
                    self._cur = None
            n += 1

    def _mix_echo(self, frame: np.ndarray, t_start: float) -> None:
        keep = []
        for seg_t, seg, rid in self._echo:
            off = int(round((t_start - seg_t) * 16000))
            if off >= len(seg):
                continue                        # finished playing
            keep.append((seg_t, seg, rid))
            a, b = max(0, -off), min(FRAME, len(seg) - off)
            if a < b:
                frame[a:b] += seg[off + a:off + b] * self.echo_gain
        self._echo = keep

    # -- camera ----------------------------------------------------------------
    async def _video_pump(self) -> None:
        while True:
            t = self.now()
            jpeg = self.camera.frame(t)
            await self.ws.send(P.encode_media(P.VIDEO_IN, self.video_seq, time.perf_counter() * 1000, jpeg))
            self.video_seq += 1
            if self.record:
                self.video_log.append((t, jpeg))
            await asyncio.sleep(max(0.0, 1.0 / self.fps - (self.now() - t)))

    # -- inbound -----------------------------------------------------------------
    async def _recv(self) -> None:
        loop = asyncio.get_running_loop()
        async for data in self.ws:
            t = time.perf_counter()
            if isinstance(data, bytes):
                rid, seq, sr, pcm = P.decode_audio_out(data)
                self.counts["audio_packets"] += 1
                r = self.replies.get(rid)
                if r is None:
                    r = self.replies[rid] = Reply(rid, t, play_start=t, play_end=t)
                    self._emit({"type": "_first_audio", "response_id": rid}, t)
                if r.interrupted_t is not None:
                    r.late_packets += 1
                    continue
                dur = len(pcm) / 2 / sr
                if self.echo_gain is not None:
                    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
                    if sr != 16000:
                        n_out = int(len(x) * 16000 / sr)
                        x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
                    self._echo.append((max(r.play_end, t), x, rid))
                r.packets += 1
                r.audio_ms += dur * 1000
                r.play_end = max(r.play_end, t) + dur
                if self.record:
                    r.chunks.append((t - self.t0, pcm, sr))
                loop.call_later(max(0.0, r.play_end - time.perf_counter()), self._maybe_drained, r, r.packets)
                continue
            msg = json.loads(data)
            self.counts[msg.get("type", "?")] += 1
            if msg["type"] == "interrupt":
                r = self.replies.get(msg["response_id"])
                played = 0.0
                if r is not None and r.interrupted_t is None:
                    r.interrupted_t = t
                    self._echo = [e for e in self._echo if e[2] != r.response_id]   # speaker goes quiet
                    played = max(0.0, min(t, r.play_end) - r.play_start) * 1000
                await self.ws.send(json.dumps({"type": "playback", "event": "stopped",
                                               "response_id": msg["response_id"], "played_ms": played}))
            elif msg["type"] == "video.rate":
                self.fps = float(msg["fps"])
            self._emit(msg, t)

    def _maybe_drained(self, r: Reply, packets: int) -> None:
        if r.interrupted_t is None and r.packets == packets and self.ws is not None:
            asyncio.ensure_future(self.ws.send(json.dumps(
                {"type": "playback", "event": "drained", "response_id": r.response_id,
                 "played_ms": r.audio_ms})))

    def _emit(self, msg: dict, t: float) -> None:
        self.messages.append((t, msg))
        for pred, fut in list(self.listeners):
            if not fut.done() and pred(msg):
                fut.set_result((t, msg))

    async def wait_for(self, pred, timeout: float = 20.0) -> tuple[float, dict]:
        fut = asyncio.get_running_loop().create_future()
        self.listeners.append((pred, fut))
        try:
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.listeners.remove((pred, fut))

    async def send_json(self, msg: dict) -> None:
        await self.ws.send(json.dumps(msg))

    def playing(self, rid: int) -> bool:
        r = self.replies.get(rid)
        return r is not None and r.interrupted_t is None and time.perf_counter() < r.play_end

    async def wait_quiet(self, rid: int | None, extra: float = 0.3, timeout: float = 60.0) -> None:
        """Wait until reply `rid` has finished (virtually) playing."""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            r = self.replies.get(rid) if rid is not None else None
            done = any(m.get("type") == "response.done" and m.get("response_id") == rid for _, m in self.messages)
            if r is None or (done and time.perf_counter() > r.play_end):
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(extra)


@dataclass
class TurnResult:
    label: str
    text: str
    response_id: int | None
    client_ttfab_ms: float | None
    server: dict
    reply_text: str
    speech_ms: float


async def ask(client: SimClient, pcm: np.ndarray, label: str = "", timeout: float = 25.0) -> TurnResult:
    """Speak one utterance and wait for the first audio of the answer."""
    known = set(client.replies)
    u = client.say(pcm, label)
    started = await u.started
    ended = await u.ended
    try:
        t_first, msg = await client.wait_for(
            lambda m: m.get("type") == "_first_audio" and m["response_id"] not in known, timeout)
    except asyncio.TimeoutError:
        return TurnResult(label, "", None, None, {}, "", (ended - started) * 1000)
    rid = msg["response_id"]
    try:
        _, metrics = await client.wait_for(
            lambda m: m.get("type") == "metrics" and m.get("kind") == "turn" and m["data"].get("response_id") == rid, 5)
        server = metrics["data"]
    except asyncio.TimeoutError:
        server = {}
    return TurnResult(label, server.get("user_text", ""), rid, (t_first - ended) * 1000, server, "",
                      (ended - started) * 1000)


def reply_text(client: SimClient, rid: int) -> str:
    for _, m in reversed(client.messages):
        if m.get("type") == "response.done" and m.get("response_id") == rid:
            return m.get("text", "")
    return "".join(m["delta"] for _, m in client.messages
                   if m.get("type") == "response.text" and m.get("response_id") == rid)
