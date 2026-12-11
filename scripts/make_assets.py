#!/usr/bin/env python3
"""Generate the speech clips used by the benchmarks and the simulated demo.

Clips are synthesised with the macOS `say` voices (several accents) when
available, otherwise with the local Piper voice. Each clip is trimmed so that
sample 0 is the first voiced sample and the last sample is the true end of
speech - that gives the benchmark an exact "user finished speaking" instant.

Output: bench/assets/speech/*.wav (16 kHz mono PCM16) + manifest.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "assets" / "speech"
SR = 16000

# (id, text, kind, extra)
#   kind = chat    -> latency benchmark prompts (no visual grounding needed)
#        = visual  -> needs the camera; `expect` = accepted answer keywords, `scene` = scene id
#        = long    -> elicits a long answer (used to test barge-in)
#        = barge   -> short interjections used to interrupt the agent
#        = context -> answer depends on an earlier turn / earlier camera view
CLIPS: list[dict] = [
    {"id": "chat_capital", "text": "What is the capital of France?", "kind": "chat", "expect": ["paris"]},
    {"id": "chat_leap", "text": "How many days are there in a leap year?", "kind": "chat", "expect": ["366"]},
    {"id": "chat_octopus", "text": "Tell me a fun fact about octopuses.", "kind": "chat"},
    {"id": "chat_goldfish", "text": "Can you suggest a name for my new goldfish?", "kind": "chat"},
    {"id": "chat_focus", "text": "What's a good way to stay focused while studying?", "kind": "chat"},
    {"id": "chat_romeo", "text": "Who wrote the play Romeo and Juliet?", "kind": "chat", "expect": ["shakespeare"]},
    {"id": "chat_boil", "text": "What is the boiling point of water in Fahrenheit?", "kind": "chat", "expect": ["212"]},
    {"id": "chat_pasta", "text": "Give me a quick tip for cooking pasta.", "kind": "chat"},
    {"id": "chat_moon", "text": "How far away is the moon?", "kind": "chat"},
    {"id": "chat_sky", "text": "Why is the sky blue?", "kind": "chat"},
    {"id": "chat_stretch", "text": "Recommend a simple stretch for my lower back.", "kind": "chat"},
    {"id": "chat_spider", "text": "How many legs does a spider have?", "kind": "chat", "expect": ["eight", "8"]},
    {"id": "vis_ball", "text": "What color is the ball I'm holding?", "kind": "visual", "scene": "red_ball", "expect": ["red"]},
    {"id": "vis_number", "text": "What number is written on this card?", "kind": "visual", "scene": "card_42", "expect": ["42", "forty-two", "forty two"],
     "voice": "Karen"},   # Tara said it in 1.1 s and lost "on this card" in every recogniser we tried
    {"id": "vis_word", "text": "Can you read the word on the sign I'm showing you?", "kind": "visual", "scene": "sign_pizza", "expect": ["pizza"]},
    {"id": "vis_shape", "text": "What shape am I showing you right now?", "kind": "visual", "scene": "green_triangle", "expect": ["triangle"]},
    {"id": "vis_mug", "text": "What color is the mug in front of the camera?", "kind": "visual", "scene": "blue_mug", "expect": ["blue"]},
    {"id": "vis_note", "text": "What does the sticky note say?", "kind": "visual", "scene": "note_call_mom", "expect": ["call mom", "mom"]},
    {"id": "ctx_ball", "text": "What color was the ball I showed you earlier?", "kind": "context", "expect": ["red"]},
    {"id": "long_dragon", "text": "Tell me a long story about a dragon who loves to bake bread.", "kind": "long"},
    {"id": "long_planes", "text": "Explain in detail how airplanes stay up in the air.", "kind": "long"},
    {"id": "long_rome", "text": "Describe the history of ancient Rome in detail.", "kind": "long"},
    {"id": "barge_stop", "text": "Wait, stop.", "kind": "barge"},
    {"id": "barge_hold", "text": "Hold on a second.", "kind": "barge"},
    {"id": "barge_never", "text": "Actually, never mind.", "kind": "barge"},
    {"id": "barge_else", "text": "Sorry, can I ask something else?", "kind": "barge"},
]

SAY_VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tara", "Reed (English (US))", "Flo (English (US))"]


def _say(text: str, voice: str, dest: Path) -> None:
    subprocess.run(
        ["say", "-v", voice, "-o", str(dest), "--file-format=WAVE", f"--data-format=LEI16@{SR}", text],
        check=True,
        capture_output=True,
    )


def _piper(text: str, dest: Path) -> None:
    from piper_tts import PiperVoice  # local import: optional dependency path

    voice_path = ROOT / "models" / "tts" / "en_US-lessac-medium.onnx"
    voice = PiperVoice.load(voice_path)
    audio = np.concatenate([c.audio_float_array for c in voice.synthesize(text)])
    # resample 22.05k -> 16k with linear interpolation (fine for test material)
    src_sr = voice.config.sample_rate
    n = int(len(audio) * SR / src_sr)
    audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    _write(dest, (audio * 32767).astype(np.int16))


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def _write(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.astype(np.int16).tobytes())


def trim(pcm: np.ndarray, rel_db: float = -40.0) -> np.ndarray:
    """Cut leading/trailing silence using a 10 ms energy envelope."""
    x = pcm.astype(np.float32) / 32768.0
    hop = SR // 100
    n = len(x) // hop
    env = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    thr = env.max() * (10 ** (rel_db / 20))
    voiced = np.where(env > thr)[0]
    if len(voiced) == 0:
        return pcm
    start = voiced[0] * hop
    end = min(len(pcm), (voiced[-1] + 1) * hop)
    return pcm[start:end]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["auto", "say", "piper"], default="auto")
    args = ap.parse_args()
    engine = args.engine
    if engine == "auto":
        engine = "say" if shutil.which("say") else "piper"
    print(f"synthesising {len(CLIPS)} clips with {engine}")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    with tempfile.TemporaryDirectory() as td:
        for i, clip in enumerate(CLIPS):
            raw = Path(td) / f"{clip['id']}.wav"
            voice = clip.pop("voice", None) or SAY_VOICES[i % len(SAY_VOICES)] if engine == "say" else "piper-lessac"
            clip.pop("voice", None)
            if engine == "say":
                _say(clip["text"], voice, raw)
            else:
                _piper(clip["text"], raw)
            pcm = trim(_read(raw))
            dest = OUT / f"{clip['id']}.wav"
            _write(dest, pcm)
            entry = dict(clip, file=dest.name, voice=voice, duration_ms=round(len(pcm) / SR * 1000, 1))
            manifest.append(entry)
            print(f"  {clip['id']:<16} {entry['duration_ms']:7.0f} ms  [{voice}]")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}/manifest.json")


if __name__ == "__main__":
    sys.exit(main())
