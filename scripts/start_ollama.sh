#!/usr/bin/env bash
# Start Ollama tuned for a low-latency voice agent on a laptop.
#
#   OLLAMA_KEEP_ALIVE=30m        never cold-start a model mid-conversation
#   OLLAMA_MAX_LOADED_MODELS=2   chat model + captioner stay resident together
#   OLLAMA_FLASH_ATTENTION=1     faster prompt processing on Metal / CUDA
#   OLLAMA_NUM_PARALLEL=1        one request slot per model: one conversation, and every
#                                extra slot costs a full KV cache
#   (optional) OLLAMA_KV_CACHE_TYPE=q8_0  8-bit KV cache: ~0.2 GB less for the captioner, but
#                                it described 17/18 test frames correctly vs 18/18 at f16
#   LLAMA_ARG_CACHE_RAM=0        disable llama-server's host-RAM prompt cache. Its default
#                                (8 GiB) keeps the KV state of every distinct image prompt;
#                                on an 8 GB machine the captioner alone grew past 7 GB and
#                                pushed the whole system into swap. The slot's own KV cache
#                                still reuses the shared prompt prefix between turns.
#
# If Ollama already runs as a desktop app / brew service, stop it first or the
# settings below will not apply.
set -euo pipefail

if curl -s --max-time 1 localhost:11434/api/version >/dev/null 2>&1; then
  echo "Ollama is already running on :11434 (settings from this script are not applied)."
  exit 0
fi

export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-2}"
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export LLAMA_ARG_CACHE_RAM="${LLAMA_ARG_CACHE_RAM:-0}"

LOG="${OLLAMA_LOG:-$(dirname "$0")/../runs/ollama.log}"
mkdir -p "$(dirname "$LOG")"
nohup ollama serve >"$LOG" 2>&1 &
for _ in $(seq 1 40); do
  if curl -s --max-time 1 localhost:11434/api/version >/dev/null 2>&1; then
    echo "Ollama started (pid $!), log: $LOG"
    exit 0
  fi
  sleep 0.5
done
echo "Ollama did not start; see $LOG" >&2
exit 1
