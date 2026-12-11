#!/usr/bin/env python3
"""Download the local model files the agent needs into ./models.

Everything here is small enough to run on a laptop CPU:

  * Silero VAD v5 (ONNX, ~2 MB)                 - voice activity detection
  * NVIDIA Parakeet TDT-CTC 110M int8 (~130 MB)  - speech recognition (sherpa-onnx)
  * Piper TTS voice (~60 MB)                    - speech synthesis

The LLM / VLM run in Ollama and are pulled separately (see scripts/setup.sh).

Usage:
    python scripts/download_models.py            # defaults
    python scripts/download_models.py --asr kroko --asr moonshine   # alternatives used in the ASR comparison
    python scripts/download_models.py --list
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
HF_PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US"

SILERO_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"

# name -> archive stem on the sherpa-onnx release page
# (must match ASR_MODEL_DIRS in vagent/config.py)
ASR_MODELS = {
    "parakeet": "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8",   # default: offline, re-decoded
    "moonshine": "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",     # offline, slightly better WER, slower
    "kroko": "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",       # true streaming transducer
}

PIPER_VOICES = {
    "lessac": ("lessac/medium", "en_US-lessac-medium"),
    "amy": ("amy/medium", "en_US-amy-medium"),
    "ryan": ("ryan/medium", "en_US-ryan-medium"),
}


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ✓ {dest.relative_to(ROOT)} (cached)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  ↓ {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "voice-agent-setup/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total and sys.stdout.isatty():
                print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    if sys.stdout.isatty():
        print()
    tmp.rename(dest)


def get_silero() -> None:
    print("[vad] Silero VAD")
    _download(SILERO_URL, MODELS / "vad" / "silero_vad.onnx")


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    dest = dest.resolve()
    for member in tar.getmembers():
        target = (dest / member.name).resolve()
        if not str(target).startswith(str(dest)):
            raise RuntimeError(f"refusing to extract outside {dest}: {member.name}")
    tar.extractall(dest)


def get_asr(name: str) -> None:
    stem = ASR_MODELS[name]
    out_dir = MODELS / "asr" / stem
    print(f"[asr] {name}: {stem}")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"  ✓ {out_dir.relative_to(ROOT)} (cached)")
        return
    archive = MODELS / "asr" / f"{stem}.tar.bz2"
    _download(f"{SHERPA}/{stem}.tar.bz2", archive)
    print("  … extracting")
    with tarfile.open(archive, "r:bz2") as tar:
        _safe_extract(tar, MODELS / "asr")
    archive.unlink()
    # Drop the fp32 duplicates and sample wavs we never load, to save disk.
    for p in out_dir.rglob("*"):
        if p.is_dir() and p.name == "test_wavs":
            shutil.rmtree(p, ignore_errors=True)


def get_piper(name: str) -> None:
    sub, stem = PIPER_VOICES[name]
    print(f"[tts] Piper voice {stem}")
    for ext in (".onnx", ".onnx.json"):
        _download(f"{HF_PIPER}/{sub}/{stem}{ext}?download=true", MODELS / "tts" / f"{stem}{ext}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asr", action="append", choices=sorted(ASR_MODELS), help="ASR model(s) to fetch")
    ap.add_argument("--voice", action="append", choices=sorted(PIPER_VOICES), help="Piper voice(s) to fetch")
    ap.add_argument("--list", action="store_true", help="list available models and exit")
    args = ap.parse_args()

    if args.list:
        print("ASR:  ", ", ".join(f"{k} ({v})" for k, v in ASR_MODELS.items()))
        print("Voice:", ", ".join(PIPER_VOICES))
        return

    get_silero()
    for name in args.asr or ["parakeet"]:
        get_asr(name)
    for name in args.voice or ["lessac"]:
        get_piper(name)
    print("done.")


if __name__ == "__main__":
    main()
