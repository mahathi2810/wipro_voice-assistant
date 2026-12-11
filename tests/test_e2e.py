"""End to end over a real WebSocket: uvicorn in-process, the production
pipeline, and the same simulated browser the benchmarks use. Models are
replaced by fakes (see conftest), so this runs anywhere in ~20 s."""
from __future__ import annotations

import asyncio
import socket

import httpx
import numpy as np
import pytest
import uvicorn

from bench.client import SimClient, ask, reply_text
from bench.scenes import SyntheticCamera
from vagent.engines import Engines
from vagent.llm import EchoClient
from vagent.server import create_app

from .conftest import FakeASR, speechlike


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _serve(settings, vision_llm=None, llm=None):
    engines = Engines(settings, asr=FakeASR(), vision_llm=vision_llm, llm=llm)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(settings, engines, warmup=False), host="127.0.0.1",
                                           port=port, log_level="warning", ws_max_size=8 * 1024 * 1024))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    return server, task, port


@pytest.fixture
async def url(settings):
    server, task, port = await _serve(settings)
    yield f"ws://127.0.0.1:{port}/ws"
    server.should_exit = True
    await task


@pytest.fixture
async def slow_llm_url(settings):
    """The model is still writing when the user interrupts (~12 words/s)."""
    server, task, port = await _serve(settings, llm=EchoClient(token_delay_ms=80))
    yield f"ws://127.0.0.1:{port}/ws"
    server.should_exit = True
    await task


@pytest.fixture
async def vision_url(settings):
    settings.vision.mode = "caption"
    settings.vision.backend = "echo"
    server, task, port = await _serve(settings, vision_llm=EchoClient(ttft_ms=50))
    yield f"ws://127.0.0.1:{port}/ws"
    server.should_exit = True
    await task


async def test_spoken_turn_streams_audio_back_fast(url):
    async with SimClient(url) as c:
        await asyncio.sleep(0.5)                                   # let the noise floor settle
        r = await ask(c, speechlike(1.2), "q1")
        assert r.response_id is not None, "no audio came back"
        # endpoint (300 ms) + fake models: comfortably inside the 500 ms budget
        assert r.client_ttfab_ms < 500, r.server
        assert r.server["user_text"] == "what can you see right now"
        assert r.server["ttfab_ms"] is not None and r.server["timeline"]["first_audio"] is not None
        await c.wait_quiet(r.response_id, timeout=20)
        assert reply_text(c, r.response_id).startswith("You said: what can you see right now")
        finals = [m for _, m in c.messages if m["type"] == "transcript" and m["final"]]
        assert len(finals) == 1
        assert c.replies[r.response_id].late_packets == 0


async def test_barge_in_stops_generation_and_playback(slow_llm_url):
    async with SimClient(slow_llm_url) as c:
        await asyncio.sleep(0.5)
        r = await ask(c, speechlike(1.0), "q1")
        await asyncio.sleep(0.3)                                    # agent is mid-sentence, still generating
        assert c.playing(r.response_id)
        assert not any(m["type"] == "response.done" for _, m in c.messages)
        u = c.say(speechlike(0.8, seed=2), "interrupt")
        started = await u.started
        t_int, _ = await c.wait_for(lambda m: m["type"] == "interrupt" and m["response_id"] == r.response_id, 3)
        assert (t_int - started) * 1000 < 250                       # onset -> interrupt received by the client
        _, done = await c.wait_for(lambda m: m["type"] == "response.done" and m["response_id"] == r.response_id, 3)
        assert done["cancelled"] is True and done["reason"] == "barge_in"
        _, m = await c.wait_for(lambda m: m["type"] == "metrics" and m["kind"] == "bargein", 3)
        assert m["data"]["cancel_ms"] < 150
        assert m["data"]["generation_stopped_ms"] is None or m["data"]["generation_stopped_ms"] < 150
        await asyncio.sleep(0.5)
        assert c.replies[r.response_id].late_packets == 0           # nothing leaked after the interrupt
        # the interruption itself becomes the next turn
        _, nxt = await c.wait_for(lambda m: m["type"] == "user_turn", 5)
        assert nxt["text"] == "what can you see right now"


async def test_barge_in_after_generation_finished_still_stops_playback(url):
    async with SimClient(url) as c:
        await asyncio.sleep(0.5)
        r = await ask(c, speechlike(1.0), "q1")
        await c.wait_for(lambda m: m["type"] == "response.done" and m["response_id"] == r.response_id, 5)
        assert c.playing(r.response_id)                              # text done, audio still playing
        u = c.say(speechlike(0.8, seed=2), "interrupt")
        started = await u.started
        t_int, _ = await c.wait_for(lambda m: m["type"] == "interrupt" and m["response_id"] == r.response_id, 3)
        assert (t_int - started) * 1000 < 250
        _, m = await c.wait_for(lambda m: m["type"] == "metrics" and m["kind"] == "bargein", 3)
        assert 0 < m["data"]["played_ms"] and m["data"]["heard_text"]


async def test_short_pause_does_not_end_the_turn(url):
    async with SimClient(url) as c:
        await asyncio.sleep(0.5)
        pause = np.zeros(int(0.15 * 16000), dtype=np.int16)        # shorter than the 300 ms endpoint
        r = await ask(c, np.concatenate([speechlike(0.7), pause, speechlike(0.7, seed=3)]), "two-part")
        assert r.response_id is not None
        await c.wait_quiet(r.response_id, timeout=20)
        turns = [m for _, m in c.messages if m["type"] == "user_turn"]
        assert len(turns) == 1
        assert len([rid for rid, rep in c.replies.items() if rep.packets]) == 1
        assert r.server["spec_attempts"] >= 1                         # it did speculate at the pause


async def test_text_input_health_and_metrics(url):
    async with SimClient(url) as c:
        await c.send_json({"type": "text", "text": "hello there"})
        _, first = await c.wait_for(lambda m: m["type"] == "_first_audio", 5)
        await c.wait_quiet(first["response_id"], timeout=20)
    http = url.replace("ws://", "http://").rsplit("/ws", 1)[0]
    async with httpx.AsyncClient() as h:
        health = (await h.get(f"{http}/api/health")).json()
        assert health["status"] == "ok" and health["engines"]
        cfg = (await h.get(f"{http}/api/config")).json()
        assert "api_key" not in cfg["llm"]
        metrics = (await h.get(f"{http}/api/metrics")).json()
        assert metrics["turns"] >= 1


async def test_camera_keyframes_captions_and_grounded_turn(vision_url):
    cam = SyntheticCamera("empty", seed=1)
    async with SimClient(vision_url, camera=cam) as c:
        await c.wait_for(lambda m: m["type"] == "caption", 5)       # initial view described
        cam.set_scene("red_ball", c.now())
        _, kf = await c.wait_for(lambda m: m["type"] == "keyframe" and m["reason"] != "initial", 6)
        await c.wait_for(lambda m: m["type"] == "caption" and m["id"] == kf["id"], 5)
        r = await ask(c, speechlike(1.0), "visual")
        assert r.response_id is not None
        assert "current view: A person sitting in front of the camera." in r.server["camera_log"]
        assert r.server["visual_tokens"] > 0
        rates = [m["fps"] for _, m in c.messages if m["type"] == "video.rate"]
        assert 5.0 in rates                                          # went active on motion / speech
