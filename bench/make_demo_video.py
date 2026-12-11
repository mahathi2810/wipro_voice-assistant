"""Record a scripted end-to-end session and render it as a video.

The simulated browser talks to the real server (real VAD, ASR, LLM,
captioner and TTS) in real time; every camera frame, microphone frame, agent
audio packet and protocol message is time-stamped on the client. The video is
then rendered from that log - nothing in it is staged or re-timed:

  left    the webcam feed the server received, a blue flash when it kept a
          keyframe, and the scene description the agent has in memory
  right   the conversation as the client saw it (live partial transcripts,
          streamed reply text, interrupted replies struck through)
  bottom  agent state, the measured time-to-first-audio of each turn against
          the 500 ms budget, and barge-in reaction times

Audio track: the microphone stream mixed with the agent's speech exactly as
the emulated player would have played it (cut off where it was interrupted).

    python -m bench.make_demo_video            # -> demo/simulation_demo.mp4
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import shutil
import subprocess
import textwrap
import wave
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .client import SimClient, ask, load_manifest
from .harness import Server
from .scenes import SyntheticCamera

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 1280, 720, 10
BG, PANEL, INK, INK2, LINE = (247, 247, 245), (255, 255, 255), (25, 25, 25), (102, 102, 102), (225, 225, 222)
BLUE, ORANGE, GREEN, RED = (37, 125, 224), (244, 114, 48), (0, 138, 23), (220, 60, 61)


# ------------------------------------------------------------------ the session
async def record(url: str) -> dict:
    clips = load_manifest()
    cam = SyntheticCamera("empty", seed=4)
    async with SimClient(url, camera=cam, record=True) as c:
        async def turn(clip_id: str, settle: float = 0.6):
            r = await ask(c, clips[clip_id]["pcm"], clip_id)
            if r.response_id is not None:
                await c.wait_quiet(r.response_id, extra=settle)
            return r

        await asyncio.sleep(2.5)
        await turn("chat_capital")
        cam.set_scene("red_ball", c.now())                    # show something, then ask about it
        await asyncio.sleep(3.0)
        await turn("vis_ball")
        cam.set_scene("empty", c.now())
        await asyncio.sleep(1.0)
        cam.set_scene("card_42", c.now())                     # lift the card while asking
        await asyncio.sleep(0.3)
        await turn("vis_number")
        r = await ask(c, clips["long_dragon"]["pcm"], "long_dragon")   # long answer ...
        await asyncio.sleep(2.8)
        await turn("barge_stop", settle=0.8)                  # ... interrupted mid-sentence
        cam.set_scene("note_call_mom", c.now())
        await asyncio.sleep(2.5)
        await turn("vis_note")
        cam.set_scene("empty", c.now())
        await asyncio.sleep(0.8)
        await turn("ctx_ball", settle=1.5)                    # needs the earlier turn / view
        end = c.now()
        replies = {rid: {"chunks": [(t, pcm, sr) for t, pcm, sr in rep.chunks],
                         "interrupted": None if rep.interrupted_t is None else rep.interrupted_t - c.t0}
                   for rid, rep in c.replies.items()}
        return {"end": end, "t0": c.t0, "messages": [(t - c.t0, m) for t, m in c.messages],
                "mic": c.mic_log, "video": c.video_log, "replies": replies}


# ------------------------------------------------------------------ audio
def mix_audio(log: dict, sr: int = 16000) -> np.ndarray:
    n = int((log["end"] + 0.5) * sr)
    out = np.zeros(n, dtype=np.float32)
    for t, pcm in log["mic"]:
        i = int((t - len(pcm) / sr) * sr)
        if 0 <= i < n:
            seg = pcm.astype(np.float32)[: n - i]
            out[i:i + len(seg)] += seg
    for rep in log["replies"].values():
        play_end = 0.0
        cut = rep["interrupted"]
        for t, pcm, src_sr in rep["chunks"]:
            x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
            dur = len(x) / src_sr
            start = max(play_end, t)
            play_end = start + dur
            if cut is not None and start >= cut:
                break
            if src_sr != sr:
                x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * sr / src_sr)), np.arange(len(x)), x)
            if cut is not None and start + dur > cut:
                x = x[: int((cut - start) * sr)]
            i = int(start * sr)
            seg = x[: max(0, n - i)]
            out[i:i + len(seg)] += 0.8 * seg
    return np.clip(out, -32768, 32767).astype(np.int16)


# ------------------------------------------------------------------ drawing
@lru_cache(maxsize=16)
def font(size: int, bold: bool = False):
    names = (["Arial Bold.ttf", "DejaVuSans-Bold.ttf"] if bold else ["Arial.ttf", "DejaVuSans.ttf"])
    for d in ("/System/Library/Fonts/Supplemental/", "/Library/Fonts/", "/usr/share/fonts/truetype/dejavu/"):
        for n in names:
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


@dataclass
class Bubble:
    who: str
    text: str
    rid: int | None = None
    live: bool = False
    interrupted: bool = False
    heard: str = ""
    ttfab: float | None = None
    ack: bool = False


@dataclass
class State:
    bubbles: list[Bubble] = field(default_factory=list)
    agent_state: str = "listening"
    caption: str = ""
    keyframe_t: float = -9.0
    keyframe_reason: str = ""
    fps: float = 1.0
    ttfabs: list[float] = field(default_factory=list)
    bargein: list[float] = field(default_factory=list)


def replay_state(msgs: list, t: float) -> State:
    st = State()
    partial: Bubble | None = None
    by_rid: dict[int, Bubble] = {}
    for mt, m in msgs:
        if mt > t:
            break
        k = m.get("type")
        if k == "transcript" and not m["final"]:
            if partial is None:
                partial = Bubble("user", m["text"], live=True)
                st.bubbles.append(partial)
            partial.text = m["text"]
        elif k == "user_turn":
            if partial is None:
                partial = Bubble("user", m["text"])
                st.bubbles.append(partial)
            partial.text, partial.live = m["text"], False
            partial = None
        elif k == "response.text":
            b = by_rid.get(m["response_id"])
            if b is None:
                b = by_rid[m["response_id"]] = Bubble("agent", "", rid=m["response_id"], live=True)
                st.bubbles.append(b)
            b.text += m["delta"]
        elif k == "response.done" and m["response_id"] in by_rid:
            by_rid[m["response_id"]].live = False
        elif k == "interrupt" and m["response_id"] in by_rid:
            by_rid[m["response_id"]].interrupted = True
        elif k == "state":
            st.agent_state = m["state"]
        elif k == "keyframe":
            st.keyframe_t, st.keyframe_reason = mt, m["reason"]
        elif k == "caption":
            st.caption = m["text"]
        elif k == "video.rate":
            st.fps = m["fps"]
        elif k == "metrics" and m["kind"] == "turn":
            d = m["data"]
            if d.get("ttfab_ms") is not None:
                st.ttfabs.append(d["ttfab_ms"])
                if d.get("response_id") in by_rid:
                    by_rid[d["response_id"]].ttfab = d["ttfab_ms"]
                    by_rid[d["response_id"]].ack = bool(d.get("ack_text"))
        elif k == "metrics" and m["kind"] == "bargein":
            st.bargein.append(m["data"]["cancel_ms"])
            for b in by_rid.values():
                if b.rid == m["data"]["response_id"]:
                    b.heard = m["data"].get("heard_text") or ""
    return st


def wrap(draw, text, fnt, width):
    lines = []
    for para in text.split("\n"):
        words, cur = para.split(), ""
        for w in words:
            trial = (cur + " " + w).strip()
            if draw.textlength(trial, font=fnt) <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def render(st: State, cam: Image.Image | None, t: float, client_ttfab: dict[int, float]) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # header
    d.text((32, 22), "Real-time multimodal voice agent", font=font(22, True), fill=INK)
    d.text((32, 52), "simulated browser session against the live server - all timings measured, nothing re-timed",
           font=font(14), fill=INK2)
    d.text((W - 32, 28), f"t = {t:5.1f} s", font=font(16), fill=INK2, anchor="ra")

    # camera
    cx, cy, cw, ch = 32, 90, 560, 420
    if cam is not None:
        im.paste(cam.resize((cw, ch)), (cx, cy))
    flash = t - st.keyframe_t
    if 0 <= flash < 0.6:
        d.rectangle([cx - 3, cy - 3, cx + cw + 3, cy + ch + 3], outline=BLUE, width=5)
        d.rounded_rectangle([cx + 10, cy + 10, cx + 205, cy + 38], radius=6, fill=BLUE)
        d.text((cx + 20, cy + 15), f"keyframe kept ({st.keyframe_reason})", font=font(14, True), fill="white")
    d.rounded_rectangle([cx + cw - 118, cy + 10, cx + cw - 10, cy + 38], radius=6, fill=(0, 0, 0))
    d.text((cx + cw - 108, cy + 15), f"camera {st.fps:g} fps", font=font(14), fill="white")
    d.text((cx, cy + ch + 14), "What the agent knows about the camera view", font=font(13, True), fill=INK2)
    for i, line in enumerate(wrap(d, st.caption or "(describing...)", font(15), cw)[:3]):
        d.text((cx, cy + ch + 34 + 20 * i), line, font=font(15), fill=INK)

    # conversation
    px, py, pw, ph = 620, 90, W - 652, 520
    d.rounded_rectangle([px, py, px + pw, py + ph], radius=10, fill=PANEL, outline=LINE)
    blocks = []
    for b in st.bubbles[-8:]:
        f = font(15)
        lines = wrap(d, b.text or "…", f, pw - 60)
        blocks.append((b, lines))
    y = py + ph - 14
    for b, lines in reversed(blocks):
        hgt = 22 * len(lines) + 30
        if y - hgt < py + 10:
            break
        y -= hgt
        user = b.who == "user"
        label = "You" if user else "Agent"
        if not user and b.rid is not None and b.rid in client_ttfab and not b.live:
            label += f"  ·  first audio {client_ttfab[b.rid]:.0f} ms"
        if user and b.live:
            label += "  (listening…)"
        if b.interrupted:
            label += "  ·  interrupted"
        d.text((px + 20, y + 4), label, font=font(12, True), fill=BLUE if user else (ORANGE if b.interrupted else INK2))
        for i, line in enumerate(lines):
            d.text((px + 20, y + 22 + 22 * i), line, font=font(15), fill=INK if not b.interrupted else INK2)
        if b.interrupted and b.heard:
            # strike through what the user never heard
            heard_words = len(b.heard.split())
            count = 0
            for i, line in enumerate(lines):
                ws = line.split()
                if count + len(ws) > heard_words:
                    start_w = max(0, heard_words - count)
                    x0 = px + 20 + d.textlength(" ".join(ws[:start_w]) + (" " if start_w else ""), font=font(15))
                    x1 = px + 20 + d.textlength(line, font=font(15))
                    d.line([x0, y + 33 + 22 * i, x1, y + 33 + 22 * i], fill=INK2, width=1)
                count += len(ws)
        y -= 6

    # status bar
    sy = 630
    colors = {"listening": GREEN, "user_speaking": BLUE, "thinking": ORANGE, "speaking": (106, 76, 226)}
    d.rounded_rectangle([32, sy, 232, sy + 54], radius=10, fill=PANEL, outline=LINE)
    d.ellipse([48, sy + 20, 62, sy + 34], fill=colors.get(st.agent_state, INK2))
    d.text((72, sy + 17), st.agent_state.replace("_", " "), font=font(17, True), fill=INK)
    # TTFAB history vs 500 ms
    bx, bw = 250, 600
    d.rounded_rectangle([bx, sy, bx + bw, sy + 54], radius=10, fill=PANEL, outline=LINE)
    d.text((bx + 14, sy + 8), "time to first audio per turn (client)", font=font(12, True), fill=INK2)
    vals = list(client_ttfab.values())
    shown = [v for (rid, v) in client_ttfab.items() if any(b.rid == rid and not b.live for b in st.bubbles)]
    scale = (bw - 150) / 1000
    x500 = bx + 14 + 500 * scale
    for i, v in enumerate(shown[-12:]):
        x = bx + 14 + min(v, 1000) * scale
        d.ellipse([x - 5, sy + 31 - 5, x + 5, sy + 31 + 5], fill=BLUE, outline="white", width=2)
    d.line([bx + 14, sy + 42, bx + 14 + 1000 * scale, sy + 42], fill=LINE, width=1)
    for xx in range(0, int(x500 - bx - 14), 10):
        d.line([bx + 14 + xx, sy + 42, bx + 18 + xx, sy + 42], fill=INK2, width=1)
    d.line([x500, sy + 22, x500, sy + 46], fill=INK2, width=2)
    d.text((x500 + 6, sy + 8), "500 ms", font=font(11), fill=INK2)
    if shown:
        d.text((bx + bw - 14, sy + 24), f"median {np.median(shown):.0f} ms", font=font(15, True), fill=INK, anchor="ra")
    del vals
    # barge-in
    gx = bx + bw + 18
    d.rounded_rectangle([gx, sy, W - 32, sy + 54], radius=10, fill=PANEL, outline=LINE)
    d.text((gx + 14, sy + 8), "barge-in: speech onset → cancel", font=font(12, True), fill=INK2)
    d.text((gx + 14, sy + 26), f"{st.bargein[-1]:.0f} ms" if st.bargein else "–", font=font(17, True), fill=INK)
    return im


# ------------------------------------------------------------------ main
async def main_async(args) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    async with Server(port=args.port, url=args.url, log=out.with_suffix(".server.log")) as url:
        log = await record(url)
    msgs = log["messages"]

    # client-side TTFAB per response: end of the user's speech -> first audio packet
    speech_ends = [t for t, m in msgs if m.get("type") == "speech" and m.get("event") == "stop"]
    client_ttfab = {}
    for t, m in msgs:
        if m.get("type") == "_first_audio":
            prev = [e for e in speech_ends if e < t]
            ttfab = next((mm["data"].get("ttfab_ms") for tt, mm in msgs if mm.get("type") == "metrics"
                          and mm.get("kind") == "turn" and mm["data"].get("response_id") == m["response_id"]), None)
            if ttfab is not None:
                client_ttfab[m["response_id"]] = ttfab
            elif prev:
                client_ttfab[m["response_id"]] = (t - prev[-1]) * 1000

    audio = mix_audio(log)
    wav = out.with_suffix(".wav")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(audio.tobytes())

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found - install it (brew install ffmpeg / apt install ffmpeg)")
    n = int(log["end"] * FPS) + 5
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(wav),
                             "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                             "-c:a", "aac", "-b:a", "96k", "-shortest", str(out)], stdin=subprocess.PIPE)
    video = log["video"]
    vi = 0
    frame = None
    for i in range(n):
        t = i / FPS
        while vi < len(video) and video[vi][0] <= t:
            frame = video[vi][1]
            vi += 1
        cam = Image.open(io.BytesIO(frame)).convert("RGB") if frame else None
        proc.stdin.write(render(replay_state(msgs, t), cam, t, client_ttfab).tobytes())
    proc.stdin.close()
    proc.wait()
    wav.unlink()
    (out.with_suffix(".json")).write_text(json.dumps(
        {"duration_s": round(log["end"], 1),
         "turns": [m["data"] for _, m in msgs if m.get("type") == "metrics" and m["kind"] == "turn"],
         "bargeins": [m["data"] for _, m in msgs if m.get("type") == "metrics" and m["kind"] == "bargein"]},
        indent=2, default=str))
    print(f"wrote {out} ({log['end']:.0f} s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "demo" / "simulation_demo.mp4"))
    ap.add_argument("--url")
    ap.add_argument("--port", type=int, default=8767)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
