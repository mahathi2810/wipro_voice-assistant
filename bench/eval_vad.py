"""Phase 1 evaluation: voice activity detection under noise.

Builds labelled test streams offline - the benchmark speech clips separated
by random pauses, mixed with three kinds of background noise at several SNRs -
and runs each detector through the production `VadSegmenter`, so the numbers
include the hysteresis/onset logic, not just raw frame scores.

Metrics
  frame P / R / F1   per 32 ms frame, prob >= threshold vs ground truth
  detected           share of utterances that produced a SpeechStarted
  onset latency      true speech start  -> SpeechStarted fired
  endpoint latency   true speech end    -> SpeechStopped fired (the pause the
                     turn manager reacts to; the turn endpoint adds 300 ms)
  false starts/min   SpeechStarted with no speech under it (noise-only stream)

    python -m bench.eval_vad            # -> results/vad.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from vagent.audio.vad import FRAME, AudioTimeline, EnergyVAD, SileroVAD, VadSegmenter, frame_probs, load_silero_session
from vagent.config import VADConfig
from vagent.events import AudioFrame, EventBus, SpeechStarted, SpeechStopped

from .client import load_manifest

ROOT = Path(__file__).resolve().parent.parent
SR = 16000
FRAME_S = FRAME / SR


# ------------------------------------------------------------------ noise
def _colored(n: int, rng, exponent: float) -> np.ndarray:
    """1/f^exponent noise (0 = white, 1 = pink, 2 = brown)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec /= f ** (exponent / 2)
    x = np.fft.irfft(spec, n)
    return x / np.std(x)


def make_noise(kind: str, n: int, rng) -> np.ndarray:
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "pink":        # fan / HVAC / road rumble
        return _colored(n, rng, 1.0)
    if kind == "cafe":        # pink bed + clatter: short decaying broadband bursts
        x = _colored(n, rng, 1.0)
        t = 0
        while t < n:
            t += int(rng.exponential(0.35) * SR) + 1
            L = int(SR * rng.uniform(0.02, 0.08))
            if t + L < n:
                x[t:t + L] += rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 4)) * rng.uniform(3, 8)
        return x / np.std(x)
    raise ValueError(kind)


def build_stream(clips: list[np.ndarray], noise: str, snr_db: float, seed: int):
    """Clips separated by 0.6-2.0 s pauses, plus noise at `snr_db` relative to
    the average speech power. Returns (pcm16, frame labels, [(start, end) s])."""
    rng = np.random.default_rng(seed)
    parts, spans, t = [np.zeros(int(SR * 1.0))], [], SR * 1.0
    for c in clips:
        x = c.astype(np.float64)
        parts.append(x)
        spans.append((t / SR, (t + len(x)) / SR))
        t += len(x)
        gap = np.zeros(int(SR * rng.uniform(0.6, 2.0)))
        parts.append(gap)
        t += len(gap)
    speech = np.concatenate(parts)
    p_speech = np.mean(np.concatenate([c.astype(np.float64) for c in clips]) ** 2)
    nz = make_noise(noise, len(speech), rng) if noise != "none" else np.zeros(len(speech))
    if noise != "none":
        nz *= np.sqrt(p_speech / 10 ** (snr_db / 10))
    mix = np.clip(speech + nz, -32768, 32767).astype(np.int16)
    labels = np.zeros(len(mix) // FRAME, dtype=bool)
    for s, e in spans:
        labels[int(s / FRAME_S):int(np.ceil(e / FRAME_S))] = True
    return mix, labels, spans


# ------------------------------------------------------------------ evaluation
class _Replay:
    def __init__(self, probs):
        self.probs, self.i = probs, 0

    def __call__(self, frame):
        p = float(self.probs[self.i])
        self.i += 1
        return p

    def reset(self):
        pass


def segment(probs: np.ndarray, cfg: VADConfig):
    """Run the production segmenter over precomputed probabilities.
    Returns [(kind, fired_at_s, sample_s)] - when the event fired and the
    speech start/end sample it reported."""
    bus, tl = EventBus(), AudioTimeline(seconds=len(probs) * FRAME_S + 1)
    replay = _Replay(probs)
    seg = VadSegmenter(cfg, replay, bus, tl)
    events = []
    bus.subscribe(SpeechStarted, lambda e: events.append(("start", replay.i * FRAME_S, e.onset_sample / SR)))
    bus.subscribe(SpeechStopped, lambda e: events.append(("stop", replay.i * FRAME_S, e.end_sample / SR)))
    pcm = np.zeros(len(probs) * FRAME, dtype=np.int16)
    tl.append(pcm, arrival=len(pcm) / SR)
    bus.subscribe(AudioFrame, seg.on_audio)
    bus.publish(AudioFrame(pcm=pcm, start_sample=0, arrival=0.0))
    return events


def evaluate(probs, labels, spans, cfg: VADConfig) -> dict:
    n = min(len(probs), len(labels))
    pred, lab = probs[:n] >= cfg.threshold, labels[:n]
    tp, fp, fn = int((pred & lab).sum()), int((pred & ~lab).sum()), int((~pred & lab).sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    events = segment(probs, cfg)
    starts = [e for e in events if e[0] == "start"]
    stops = [e for e in events if e[0] == "stop"]
    onset, endpoint, detected = [], [], 0
    for s, e in spans:
        st = [x for x in starts if s - 0.3 <= x[1] <= e]
        if st:
            detected += 1
            onset.append((st[0][1] - s) * 1000)
        sp = [x for x in stops if e - 0.3 <= x[1] <= e + 1.5]
        if sp:
            endpoint.append((sp[0][1] - e) * 1000)
    false = [x for x in starts if not any(s - 0.3 <= x[1] <= e + 0.3 for s, e in spans)]
    return {
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "utterances": len(spans), "detected": detected,
        "onset_ms_median": round(float(np.median(onset)), 1) if onset else None,
        "endpoint_ms_median": round(float(np.median(endpoint)), 1) if endpoint else None,
        "endpoint_ms_p90": round(float(np.percentile(endpoint, 90)), 1) if endpoint else None,
        "false_starts": len(false),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "vad.json"))
    ap.add_argument("--snr", default="20,10,5,0")
    args = ap.parse_args()

    cfg = VADConfig()
    clips = [c["pcm"] for c in load_manifest().values()]
    detectors = {"energy": EnergyVAD()}
    if Path(cfg.model_path).exists():
        detectors["silero"] = SileroVAD(load_silero_session(cfg.model_path))
    else:
        print("Silero model missing - run `make models`; evaluating the energy baseline only")

    rows = []
    conditions = [("none", None)] + [(k, float(s)) for k in ("white", "pink", "cafe") for s in args.snr.split(",")]
    for ci, (noise, snr) in enumerate(conditions):
        mix, labels, spans = build_stream(clips, noise, snr or 0.0, seed=100 + ci)
        for name, det in detectors.items():
            t0 = time.perf_counter()
            probs = frame_probs(det, mix)
            ms_per_frame = (time.perf_counter() - t0) * 1000 / len(probs)
            r = evaluate(probs, labels, spans, cfg)
            r.update(detector=name, noise=noise, snr_db=snr, ms_per_frame=round(ms_per_frame, 3))
            rows.append(r)
            print(f"{name:7} {noise:6} {str(snr):>5} dB  F1 {r['f1']:.3f}  P {r['precision']:.3f} R {r['recall']:.3f}  "
                  f"detected {r['detected']}/{r['utterances']}  onset {r['onset_ms_median']} ms  "
                  f"endpoint {r['endpoint_ms_median']} ms  false {r['false_starts']}")

    # false triggers on 5 minutes of noise only (no speech at all)
    rng = np.random.default_rng(7)
    noise_only = []
    for kind in ("pink", "cafe"):
        nz = make_noise(kind, SR * 150, rng) * 32768 * 10 ** (-35 / 20)        # -35 dBFS room noise
        pcm = np.clip(nz, -32768, 32767).astype(np.int16)
        for name, det in detectors.items():
            starts = [e for e in segment(frame_probs(det, pcm), cfg) if e[0] == "start"]
            noise_only.append({"detector": name, "noise": kind, "minutes": 2.5,
                               "false_starts_per_min": round(len(starts) / 2.5, 2)})
            print(f"{name:7} {kind:6} noise only: {len(starts) / 2.5:.2f} false starts / min")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": {"threshold": cfg.threshold, "neg_threshold": cfg.neg_threshold,
                                          "onset_ms": cfg.onset_ms, "stop_ms": cfg.stop_ms},
                               "conditions": rows, "noise_only": noise_only}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
