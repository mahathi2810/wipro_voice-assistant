"""Phase 2 evaluation: how many frames reach the vision model, and what is lost.

A scripted 4-minute synthetic webcam session (objects held up for 1.5-12 s,
brief hand-passes that should be ignored, continuous sensor noise, exposure
drift and body sway) is replayed through four strategies:

  every frame   every frame at the 5 fps capture rate goes to the model
  uniform 1 fps one frame per second (the usual "just downsample" answer)
  uniform 0.2   one frame every 5 s
  adaptive      ours: KeyframeSelector + RateController (client sends 1 fps
                when idle, 5 fps while something moves)

Metrics
  model images / tokens per minute   what the VLM would have to read
  event recall      share of held objects captured by a sharp, settled frame
                    while they were held
  latency           object settled -> first such frame (what bounds how soon
                    the agent can know about it)
  blurred           kept frames taken mid-motion (useless to a captioner)
  hand passes kept  brief pass-throughs (object in and out within ~1 s) that
                    still produced a model image
  redundant         kept frames showing the same thing as the previous one

    python -m bench.eval_frames            # -> results/frames.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from vagent.config import VisionConfig
from vagent.vision.frames import analyze, image_tokens
from vagent.vision.selector import KeyframeSelector, RateController

from .scenes import SCENES, SyntheticCamera

ROOT = Path(__file__).resolve().parent.parent
CAPTURE_FPS = 5.0
ENTER = SyntheticCamera.ENTER_S


def script(seed: int = 0, seconds: float = 240.0):
    """[(t, scene, kind)] with kind = hold | transient | clear."""
    rng = np.random.default_rng(seed)
    objects = [s for s in SCENES if s != "empty"]
    events, t = [], 3.0
    while t < seconds - 15:
        r = rng.random()
        if r < 0.2:                                   # hand passes through: in and straight out again
            events.append((t, str(rng.choice(objects)), "transient"))
            t += 0.4
            events.append((t, "empty", "clear"))
            t += rng.uniform(3, 8)
        else:
            events.append((t, str(rng.choice(objects)), "hold"))
            t += rng.uniform(1.5, 12.0)
            events.append((t, "empty", "clear"))
            t += rng.uniform(2, 10)
    return events


def holds(events, seconds):
    """Intervals [(settled_t, end_t, scene)] during which an object is held still."""
    out = []
    for i, (t, scene, kind) in enumerate(events):
        if kind == "hold":
            end = events[i + 1][0] if i + 1 < len(events) else seconds
            out.append((t + ENTER, end, scene))
    return out


def scene_at(events, t):
    """(scene, moving) at time t."""
    cur, start = "empty", -10.0
    for et, scene, _ in events:
        if et <= t:
            cur, start = scene, et
    return cur, 0 < (t - start) / ENTER < 1


def run(strategy: str, events, seconds: float, cfg: VisionConfig):
    cam = SyntheticCamera("empty", seed=11)
    sel, rate = KeyframeSelector(cfg), RateController(cfg)
    kept: list[float] = []
    frames = 0
    analyze_s = 0.0
    fps = cfg.idle_fps if strategy == "adaptive" else CAPTURE_FPS
    t, next_uniform, ei = 0.0, 0.0, 0
    period = {"uniform_1fps": 1.0, "uniform_0.2fps": 5.0}.get(strategy)
    while t < seconds:
        while ei < len(events) and events[ei][0] <= t:
            cam.set_scene(events[ei][1], events[ei][0])
            ei += 1
        frames += 1
        if strategy == "every_frame":
            kept.append(t)
        elif period is not None:
            if t >= next_uniform - 1e-9:
                kept.append(t)
                next_uniform += period
        else:
            jpeg = cam.frame(t)
            a0 = time.perf_counter()
            info = analyze(jpeg)
            d = sel.update(info, jpeg, t)
            analyze_s += time.perf_counter() - a0
            if d is not None:
                kept.append(d.t)
            busy = sel.state == KeyframeSelector.SETTLING or sel.last_motion >= sel.motion_threshold
            new = rate.update(t, busy=busy)
            if new is not None:
                fps = new
        t += 1.0 / fps
    return kept, frames, analyze_s


def score(kept, frames, analyze_s, events, seconds, per_image):
    hs = holds(events, seconds)
    captured, lat = 0, []
    for settled, end, _ in hs:
        good = [k for k in kept if settled <= k < end and not scene_at(events, k)[1]]
        if good:
            captured += 1
            lat.append(good[0] - settled)
    passes = [(t, t + 0.4 + ENTER) for t, _, kind in events if kind == "transient"]
    transient_kept = sum(1 for a, b in passes if any(a <= k <= b + 0.5 for k in kept))
    states = [scene_at(events, k) for k in kept]
    blurred = sum(1 for _, moving in states if moving)
    redundant = sum(1 for a, b in zip(states, states[1:]) if a[0] == b[0] and not b[1])
    minutes = seconds / 60
    return {
        "frames_seen": frames,
        "model_images": len(kept),
        "images_per_min": round(len(kept) / minutes, 1),
        "tokens_per_min": round(len(kept) * per_image / minutes),
        "held_objects": len(hs),
        "event_recall": round(captured / len(hs), 3) if hs else None,
        "latency_s_median": round(float(np.median(lat)), 2) if lat else None,
        "latency_s_p90": round(float(np.percentile(lat, 90)), 2) if lat else None,
        "blurred": blurred,
        "redundant": redundant,
        "hand_passes": len(passes),
        "hand_passes_kept": transient_kept,
        "analyze_ms_per_frame": round(analyze_s * 1000 / frames, 2) if analyze_s else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=240.0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default=str(ROOT / "results" / "frames.json"))
    args = ap.parse_args()
    cfg = VisionConfig()
    per_image = image_tokens(448, 336, "qwen")          # one 448x336 keyframe for a Qwen-style VLM
    strategies = ["every_frame", "uniform_1fps", "uniform_0.2fps", "adaptive"]
    runs = []
    for seed in (int(s) for s in args.seeds.split(",")):
        events = script(seed, args.seconds)
        for st in strategies:
            r = score(*run(st, events, args.seconds, cfg), events, args.seconds, per_image)
            r.update(strategy=st, seed=seed, seconds=args.seconds)
            runs.append(r)
            print(f"seed {seed} {st:15} images/min {r['images_per_min']:6}  recall {r['event_recall']}  "
                  f"latency {r['latency_s_median']} s  blurred {r['blurred']}  redundant {r['redundant']}")
    summary = []
    for st in strategies:
        rs = [r for r in runs if r["strategy"] == st]
        lat = [r["latency_s_median"] for r in rs if r["latency_s_median"] is not None]
        summary.append({
            "strategy": st,
            "images_per_min": round(float(np.mean([r["images_per_min"] for r in rs])), 1),
            "tokens_per_min": round(float(np.mean([r["tokens_per_min"] for r in rs]))),
            "event_recall": round(float(np.mean([r["event_recall"] for r in rs])), 3),
            "latency_s_median": round(float(np.median(lat)), 2) if lat else None,
            "blurred_share": round(sum(r["blurred"] for r in rs) / max(1, sum(r["model_images"] for r in rs)), 3),
            "redundant_share": round(sum(r["redundant"] for r in rs) / max(1, sum(r["model_images"] for r in rs)), 3),
            "hand_passes_kept": f'{sum(r["hand_passes_kept"] for r in rs)}/{sum(r["hand_passes"] for r in rs)}',
            "frames_analyzed_per_min": round(float(np.mean([r["frames_seen"] for r in rs])) * 60 / rs[0]["seconds"], 1),
            "analyze_ms_per_frame": rs[0]["analyze_ms_per_frame"],
        })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seconds": args.seconds, "tokens_per_image": per_image,
                               "summary": summary, "runs": runs}, indent=2))
    for s in summary:
        print(s)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
