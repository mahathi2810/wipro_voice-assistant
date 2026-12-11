#!/usr/bin/env bash
# One-shot setup on macOS or Linux:
#   1. Python virtualenv + dependencies
#   2. local speech models (Silero VAD, Parakeet ASR, Piper voice)
#   3. Ollama + the chat and caption models
# Safe to re-run: every step skips work that is already done.
set -euo pipefail
cd "$(dirname "$0")/.."

LLM_MODEL="${LLM_MODEL:-qwen2.5:1.5b}"
VISION_MODEL="${VISION_MODEL:-moondream}"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
      PYTHON="$c"; break
    fi
  done
fi
[ -n "$PYTHON" ] || { echo "Python >= 3.10 is required" >&2; exit 1; }

echo "==> Python: $($PYTHON --version)"
[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt -r requirements-dev.txt

echo "==> speech models"
.venv/bin/python scripts/download_models.py

echo "==> Ollama"
if ! command -v ollama >/dev/null; then
  if [ "$(uname)" = "Darwin" ] && command -v brew >/dev/null; then
    brew install ollama
  else
    echo "Install Ollama from https://ollama.com/download (or: curl -fsSL https://ollama.com/install.sh | sh)," >&2
    echo "then re-run this script. To run without it: LLM_BACKEND=anthropic or LLM_BACKEND=echo." >&2
    exit 1
  fi
fi
bash scripts/start_ollama.sh
ollama pull "$LLM_MODEL"
ollama pull "$VISION_MODEL"

if [ ! -f bench/assets/speech/manifest.json ]; then
  echo "==> benchmark speech clips"
  .venv/bin/python scripts/make_assets.py
fi

echo
echo "Done. Start the agent with:  make run   (then open http://127.0.0.1:8000)"
