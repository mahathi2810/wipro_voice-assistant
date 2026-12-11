"""Phase 3 benchmark: time-to-first-audio-byte and visual-verbal accuracy.

Starts the server (or uses --url), connects the simulated browser with a
synthetic webcam, and plays the recorded questions in real time:

  * 12 general questions (5 with a known answer),
  * 6 visual questions, each asked twice: "settled" (object held up 4 s
    before the question) and "fresh" (held up 0.3 s before - the user lifts
    it while starting to talk, the hard case).

TTFAB is measured on the client: from the true last sample of the user's
speech (the clips are trimmed, so it is exact) to the arrival of the first
agent audio packet. It therefore includes VAD endpointing, the network hop
and everything on the server. The server's own breakdown is stored per turn.

    python -m bench.run_latency --reps 3                         # -> results/latency_speed.json
    python -m bench.run_latency --profile quality --env LLM_MODEL=qwen2.5:3b
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from .client import SimClient, ask, load_manifest, reply_text
from .harness import Server
from .scenes import SyntheticCamera

ROOT = Path(__file__).resolve().parent.parent


def _stats(xs) -> dict | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    a = np.array(xs, dtype=float)
    return {"n": len(a), "mean": round(a.mean(), 1), "p50": round(np.percentile(a, 50), 1),
            "p90": round(np.percentile(a, 90), 1), "p95": round(np.percentile(a, 95), 1),
            "min": round(a.min(), 1), "max": round(a.max(), 1),
            "under_500ms": round(float((a < 500).mean()), 3)}


def correct(text: str, expect: list[str] | None) -> bool | None:
    if not expect:
        return None
    t = text.lower().replace(",", "")
    return any(k in t for k in expect)


async def session(url: str, reps: int, gap: float, log) -> tuple[list[dict], dict]:
    clips = load_manifest()
    chat = [c for c in clips.values() if c["kind"] == "chat"]
    visual = [c for c in clips.values() if c["kind"] == "visual"]
    cam = SyntheticCamera("empty", seed=5)
    turns: list[dict] = []
    async with SimClient(url, camera=cam) as c:
        await asyncio.sleep(3.0)                       # initial keyframe + caption, noise floor
        warm = await ask(c, chat[0]["pcm"], "warmup")  # not counted
        await c.wait_quiet(warm.response_id)
        for rep in range(reps):
            plan = [("chat", x, None) for x in chat]
            plan += [("visual", x, "settled") for x in visual] + [("visual", x, "fresh") for x in visual]
            rng = np.random.default_rng(rep)
            order = rng.permutation(len(plan))
            for i in order:
                kind, clip, mode = plan[i]
                if kind == "visual":
                    cam.set_scene(clip["scene"], c.now())
                    await asyncio.sleep(4.0 if mode == "settled" else 0.3)
                r = await ask(c, clip["pcm"], clip["id"])
                if r.response_id is not None:
                    await c.wait_quiet(r.response_id)
                text = reply_text(c, r.response_id) if r.response_id is not None else ""
                s = r.server
                row = {
                    "rep": rep, "clip": clip["id"], "kind": kind, "mode": mode, "voice": clip.get("voice"),
                    "question": clip["text"], "heard": s.get("user_text"), "reply": text,
                    "correct": correct(text, clip.get("expect")),
                    "client_ttfab_ms": None if r.client_ttfab_ms is None else round(r.client_ttfab_ms, 1),
                    "speech_ms": round(r.speech_ms),
                    **{k: s.get(k) for k in ("ttfab_ms", "answer_audio_ms", "commit_ms", "asr_ms", "visual_wait_ms",
                                             "llm_ttft_ms", "first_chunk_ms", "tts_first_ms", "held_for_commit_ms",
                                             "pipeline_ms", "speculation", "spec_attempts", "ack_text",
                                             "visual_tokens", "caption_ready", "camera_log", "first_chunk_text",
                                             "prompt_tokens", "output_tokens", "timeline")},
                }
                turns.append(row)
                log(f"[{len(turns):3}] {clip['id']:<14} {mode or '':8} ttfab {row['client_ttfab_ms']} ms  "
                    f"answer {row['answer_audio_ms']}  ok={row['correct']}  | {text[:70]!r}")
                if kind == "visual":
                    cam.set_scene("empty", c.now())
                await asyncio.sleep(gap)
        await c.send_json({"type": "stats"})
        _, st = await c.wait_for(lambda m: m.get("type") == "stats", 5)
        return turns, {"ready": c.ready, "stats": st["data"]}


def summarize(turns: list[dict]) -> dict:
    def sel(**kw):
        return [t for t in turns if all(t.get(k) == v for k, v in kw.items())]

    acc = lambda ts: (round(sum(1 for t in ts if t["correct"]) / len(ts), 3) if ts else None)
    graded_chat = [t for t in sel(kind="chat") if t["correct"] is not None]
    out = {
        "turns": len(turns),
        "no_reply": sum(1 for t in turns if t["client_ttfab_ms"] is None),
        "ttfab_client": _stats(t["client_ttfab_ms"] for t in turns),
        "ttfab_client_chat": _stats(t["client_ttfab_ms"] for t in sel(kind="chat")),
        "ttfab_client_visual_settled": _stats(t["client_ttfab_ms"] for t in sel(kind="visual", mode="settled")),
        "ttfab_client_visual_fresh": _stats(t["client_ttfab_ms"] for t in sel(kind="visual", mode="fresh")),
        "ttfab_server": _stats(t["ttfab_ms"] for t in turns),
        "answer_audio_visual_fresh": _stats(t["answer_audio_ms"] for t in sel(kind="visual", mode="fresh")),
        "acknowledged": sum(1 for t in turns if t.get("ack_text")),
        "speculation_hit_rate": round(sum(1 for t in turns if t.get("speculation") == "hit") / max(1, len(turns)), 3),
        "stage_p50_ms": {k: (_stats(t.get(k) for t in sel(kind="chat")) or {}).get("p50")
                         for k in ("commit_ms", "asr_ms", "llm_ttft_ms", "first_chunk_ms", "tts_first_ms",
                                   "held_for_commit_ms", "pipeline_ms")},
        "accuracy_chat": acc(graded_chat),
        "accuracy_visual_settled": acc(sel(kind="visual", mode="settled")),
        "accuracy_visual_fresh": acc(sel(kind="visual", mode="fresh")),
        "asr_exact": round(sum(1 for t in turns if (t["heard"] or "").lower().strip(" ?.!")
                               == t["question"].lower().strip(" ?.!")) / max(1, len(turns)), 3),
    }
    out["accuracy_visual"] = acc(sel(kind="visual"))
    return out


async def main_async(args) -> None:
    env = dict(kv.split("=", 1) for kv in args.env)
    out = Path(args.out or ROOT / "results" / f"latency_{args.profile}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log")
    logf = open(log_path, "w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    async with Server(port=args.port, env=env, url=args.url, log=out.with_suffix(".server.log")) as url:
        turns, meta = await session(url, args.reps, args.gap, log)
    result = {"profile": args.profile, "env": env, "reps": args.reps, "duration_s": round(time.time() - t0),
              "engines": meta["ready"].get("engines"), "config": meta["ready"].get("config"),
              "session_stats": meta["stats"], "summary": summarize(turns), "turns": turns}
    out.write_text(json.dumps(result, indent=2))
    log(json.dumps(result["summary"], indent=2))
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=3, help="passes over the question set")
    ap.add_argument("--profile", default="speed", help="label for the output file")
    ap.add_argument("--env", action="append", default=[], help="server env override, e.g. LLM_MODEL=qwen2.5:3b")
    ap.add_argument("--url", help="use an already running server (ws://host:port/ws)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--gap", type=float, default=0.8, help="seconds of silence between turns")
    ap.add_argument("--out")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
