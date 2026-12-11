"""Phase 4 benchmark: barge-in.

Each trial asks for a long answer, waits a random 0.6-2.5 s into the agent's
speech, then interrupts with a short phrase ("Wait, stop.", "Hold on a
second." ...). Measured per trial:

  client interrupt     true start of the user's speech -> `interrupt` message
                       received by the client (what the user experiences: the
                       browser stops playback the moment it arrives)
  server detect        speech onset -> VAD fired (server clock)
  server cancel        speech onset -> generation cancelled + interrupt queued
  generation stopped   speech onset -> LLM stream and TTS thread actually ended
  client ack           speech onset -> client confirmed playback stopped
  late packets         audio packets of the cancelled response that still
                       arrived after the interrupt (should be 0)
  heard / next turn    what the agent knows the user heard; whether the
                       interruption itself was transcribed as the next turn

A second phase checks the opposite failure - false barge-ins - by letting the
agent talk with its own voice leaking back into the microphone (`--echo-db`,
the residual a browser echo canceller leaves on laptop speakers).

    python -m bench.run_bargein --trials 12          # -> results/bargein.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from .client import SimClient, ask, load_manifest
from .harness import Server

ROOT = Path(__file__).resolve().parent.parent


def _stats(xs) -> dict | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    a = np.array(xs, dtype=float)
    return {"n": len(a), "mean": round(a.mean(), 1), "p50": round(np.percentile(a, 50), 1),
            "p90": round(np.percentile(a, 90), 1), "p95": round(np.percentile(a, 95), 1),
            "max": round(a.max(), 1), "under_150ms": round(float((a < 150).mean()), 3)}


async def trials(url: str, n: int, log) -> list[dict]:
    clips = load_manifest()
    longs = [c for c in clips.values() if c["kind"] == "long"]
    barges = [c for c in clips.values() if c["kind"] == "barge"]
    rng = np.random.default_rng(42)
    rows = []
    async with SimClient(url) as c:
        await asyncio.sleep(2.0)
        for i in range(n):
            q, b = longs[i % len(longs)], barges[i % len(barges)]
            r = await ask(c, q["pcm"], q["id"])
            if r.response_id is None:
                log(f"[{i}] no reply to {q['id']}")
                continue
            rid = r.response_id
            delay = float(rng.uniform(0.6, 2.5))
            await asyncio.sleep(delay)
            if not c.playing(rid):
                log(f"[{i}] reply already finished after {delay:.1f}s - skipped")
                await c.wait_quiet(rid)
                continue
            generating = not any(m.get("type") == "response.done" and m.get("response_id") == rid
                                 for _, m in c.messages)
            u = c.say(b["pcm"], b["id"])
            started = await u.started
            row = {"trial": i, "question": q["id"], "interjection": b["text"], "delay_s": round(delay, 2),
                   "generating_at_interrupt": generating}
            try:
                t_int, _ = await c.wait_for(lambda m: m.get("type") == "interrupt" and m.get("response_id") == rid, 5)
                row["client_interrupt_ms"] = round((t_int - started) * 1000, 1)
            except asyncio.TimeoutError:
                row["client_interrupt_ms"] = None
            try:
                _, m = await c.wait_for(lambda m: m.get("type") == "metrics" and m.get("kind") == "bargein"
                                        and m["data"].get("response_id") == rid, 3)
                row.update({k: m["data"].get(k) for k in ("detect_ms", "cancel_ms", "generation_stopped_ms",
                                                         "client_stop_ms", "played_ms", "heard_text")})
                if (row.get("generation_stopped_ms") or 0) < 0:      # it had finished writing before the user spoke
                    row["generation_stopped_ms"] = None
            except asyncio.TimeoutError:
                pass
            try:
                _, ut = await c.wait_for(lambda m: m.get("type") == "user_turn", 8)
                row["next_turn"] = ut["text"]
                _, fa = await c.wait_for(lambda m: m.get("type") == "_first_audio" and m["response_id"] != rid, 10)
                await c.wait_quiet(fa["response_id"])
            except asyncio.TimeoutError:
                row["next_turn"] = None
            row["late_packets"] = c.replies[rid].late_packets
            rows.append(row)
            log(f"[{i}] {b['text']:<34} client {row.get('client_interrupt_ms')} ms  detect {row.get('detect_ms')}  "
                f"cancel {row.get('cancel_ms')}  gen-stop {row.get('generation_stopped_ms')}  "
                f"ack {row.get('client_stop_ms')}  late {row['late_packets']}  next={row.get('next_turn')!r}")
            await asyncio.sleep(0.8)
    return rows


async def echo_check(url: str, n: int, echo_db: float, log) -> dict:
    """Let the agent finish long answers while its own voice leaks into the mic."""
    clips = load_manifest()
    longs = [c for c in clips.values() if c["kind"] == "long"]
    false_interrupts, spoken_ms = 0, 0.0
    async with SimClient(url, echo_db=echo_db, seed=9) as c:
        await asyncio.sleep(2.0)
        for i in range(n):
            r = await ask(c, longs[i % len(longs)]["pcm"], "echo")
            if r.response_id is None:
                continue
            await c.wait_quiet(r.response_id, extra=0.5)
            rep = c.replies[r.response_id]
            spoken_ms += rep.audio_ms
            if rep.interrupted_t is not None:
                false_interrupts += 1
            log(f"[echo {i}] reply {rep.audio_ms / 1000:.1f}s audio, interrupted={rep.interrupted_t is not None}")
            await asyncio.sleep(0.8)
    return {"echo_db": echo_db, "answers": n, "agent_speech_s": round(spoken_ms / 1000, 1),
            "false_interrupts": false_interrupts}


async def main_async(args) -> None:
    env = dict(kv.split("=", 1) for kv in args.env)
    env.setdefault("VISION_MODE", "off")            # barge-in does not involve the camera
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logf = open(out.with_suffix(".log"), "w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    async with Server(port=args.port, env=env, url=args.url, log=out.with_suffix(".server.log")) as url:
        rows = await trials(url, args.trials, log)
        echo = [await echo_check(url, args.echo_answers, db, log) for db in args.echo_db] if args.echo_answers else []
    summary = {
        "trials": len(rows),
        "client_interrupt_ms": _stats(r.get("client_interrupt_ms") for r in rows),
        "detect_ms": _stats(r.get("detect_ms") for r in rows),
        "cancel_ms": _stats(r.get("cancel_ms") for r in rows),
        "generation_stopped_ms": _stats(r.get("generation_stopped_ms") for r in rows),
        "client_stop_ms": _stats(r.get("client_stop_ms") for r in rows),
        "late_packets_total": sum(r["late_packets"] for r in rows),
        "generating_at_interrupt": sum(1 for r in rows if r["generating_at_interrupt"]),
        "interjection_transcribed": sum(1 for r in rows if r.get("next_turn")),
        "echo": echo,
    }
    out.write_text(json.dumps({"env": env, "duration_s": round(time.time() - t0), "summary": summary,
                               "trials": rows}, indent=2))
    log(json.dumps(summary, indent=2))
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--echo-answers", type=int, default=3, help="long answers per echo level (0 = skip)")
    ap.add_argument("--echo-db", type=float, action="append", default=None,
                    help="speaker->mic leakage in dB (default: -30 and -20)")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--url")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--out", default=str(ROOT / "results" / "bargein.json"))
    args = ap.parse_args()
    args.echo_db = args.echo_db or [-30.0, -20.0]
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
