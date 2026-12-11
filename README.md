# Real-time multimodal voice agent

A voice agent that watches your webcam, listens to your microphone and talks back, all over one WebSocket. It is built for a sub-500 ms time to first audio and barge-in under 150 ms. Every model runs locally on a laptop: speech recognition, speech synthesis, voice activity detection, the language model and the vision model. No API key is needed.

```
browser ──(PCM16 20 ms frames + JPEG frames, one WebSocket)──► server ──(streamed PCM16 speech)──► browser
```

* **Streaming ingestion and VAD**: 16 kHz audio frames go through Silero VAD v5 (ONNX) with hysteresis and a stricter threshold while the agent is speaking.
* **Visual buffering**: the camera rate adapts (1 fps idle, 5 fps on motion or speech). Only settled, changed keyframes are kept and described in the background by a small vision model. The LLM gets ~100 tokens of scene text instead of images.
* **Pipelined generation**: recognition, LLM and TTS start speculatively at the first pause, during the 300 ms end-of-turn wait. LLM tokens are cut into short phrases and synthesised while the model is still writing. Audio streams to the browser in 200 ms packets.
* **Barge-in**: user speech while the agent talks cancels the LLM stream and the TTS thread, drops queued audio and tells the browser to stop playback, in ~70 ms.
* **Context**: the conversation history and a rolling camera log (what was shown and when) carry across turns.

Measured results (tables and charts) are in [results/summary.md](results/summary.md).

## Quick start (macOS / Linux)

```bash
make setup     # venv + Python deps, speech models (~400 MB), Ollama + qwen2.5:1.5b + moondream
make run       # http://127.0.0.1:8000. Allow camera + microphone, use headphones or the laptop speaker
```

`make setup` runs [scripts/setup.sh](scripts/setup.sh). Step by step:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python scripts/download_models.py      # Silero VAD, Parakeet ASR, Piper voice -> models/
bash scripts/start_ollama.sh                       # Ollama with low-latency settings
ollama pull qwen2.5:1.5b && ollama pull moondream
.venv/bin/python -m vagent                         # serves web/ and /ws on :8000
```

Requirements: Python ≥ 3.10, ~3 GB free RAM for the two Ollama models, ffmpeg (only for the demo video). Tested on an Apple M2 with 8 GB. On that machine, with both models loaded, the median time to first audio is 834 ms: the machine is short of memory, and the language model's first token slows from ~120 ms to ~450 ms. Barge-in is ~75 ms. Details are in results/summary.md.

Without Ollama: `LLM_BACKEND=anthropic ANTHROPIC_API_KEY=... make run` uses Claude. `make run-offline` uses an echo model, which only checks the audio path.

Docker: `docker compose up --build` starts the agent and Ollama. Containers on macOS have no GPU access, so they run slower than the native numbers in the report.

## Using it

Open http://127.0.0.1:8000, press **Start** and talk. Hold something up to the camera and ask "what am I holding?". Talk over the agent to interrupt it. The page shows:

* the conversation, with partial transcripts and the part of an interrupted reply you did not hear struck through,
* the keyframes the server kept and their descriptions,
* a per-turn latency timeline against the 500 ms budget, plus session, vision and engine stats.

## Architecture

```
                     ┌──────────────────────── Session (one per connection, private EventBus) ─────────────────────────┐
 WebSocket  ──audio──►  AudioTimeline ─► VadSegmenter ─► SpeechStarted / SpeechStopped ─┐                             │
 (binary +           │        │                                                          ▼                             │
  JSON)              │        └──────► ASRWorker (Parakeet, re-decoded every 250 ms) ─► TurnManager ──► ResponseJob     │
             ──video─►  VisionPipeline: analyze ─► KeyframeSelector ─► VisualMemory        │  speculation,  LLM stream  │
                     │                 RateController ─► video.rate     └─► Captioner      │  endpointing,  ─► chunker   │
                     │                                     (moondream, background)         │  barge-in       ─► Piper TTS│
 WebSocket ◄─────────┤  Outbox (interrupt jumps the queue) ◄── AudioOutput (200 ms packets) ◄──────────────────────────┘
                     └─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Every stage talks only through typed events ([vagent/events.py](vagent/events.py)), dispatched synchronously in the event loop. Blocking model calls (VAD, ASR, TTS) run on worker threads, and LLM calls are async HTTP streams. Models are loaded once per process ([vagent/engines.py](vagent/engines.py)) and shared by sessions.

### The latency path

1. **VAD** marks the pause 64 ms after the last voiced frame.
2. At that first pause the **speculative pipeline** starts: final ASR (~45 ms), then the LLM request (first token ~120 ms when memory is not short), then the first phrase of ≥ 4 words or a clause, then Piper TTS (~50 ms). Audio is held back.
3. The **endpoint timer** (300 ms of silence, or 750 ms if the transcript ends in "and", "the" or "um") commits the turn and releases the held audio. If the user starts talking again first, the speculative job is cancelled. If the words changed, it is restarted.

TTFAB is therefore roughly max(endpoint, pipeline) instead of their sum. Breakdown chart: [results/ttfab_breakdown.png](results/ttfab_breakdown.png).

### Vision without blowing up the context

* Each frame is decoded at 1/4 scale in the JPEG's DCT domain and reduced to a 64×48 luma+chroma thumbnail (~0.8 ms per frame). The thumbnail is compared to the last keyframe on an 8×6 grid with a ±1 px shift-tolerant difference, so noise, exposure drift and body sway don't count as changes.
* State machine: STABLE → SETTLING → keyframe, taken once the view stops moving (the sharp frame, not the motion blur). Brief hand passes that return to the old view are ignored. While the user is talking, settling is faster.
* A background captioner (moondream via Ollama) describes each keyframe. Descriptions of a view seen before are reused. New captions do not start while the reply model is generating.
* Each prompt gets a short camera log: the last 3 descriptions with their age ("current view", "12s ago"). A visual question asked while the scene is still changing waits for that view's description, bounded at 3 s. If the wait passes 200 ms, the agent first says "Let me take a look."
* `VISION_MODE=image|hybrid` attaches the keyframe image itself, for vision-capable chat models (for example Claude via `LLM_BACKEND=anthropic`).

### Barge-in

When the agent is speaking, VAD uses a stricter threshold (0.6). Speech onset then:

* cancels the `ResponseJob`, which closes the LLM HTTP stream and stops the TTS thread before its next phrase,
* puts an `interrupt` message ahead of any queued audio and drops that audio,
* makes the browser stop its `AudioBufferSource`s and report how many milliseconds it actually played.

The history records only the words the user heard, plus an "interrupted" marker. The interruption itself becomes the next user turn.

## Protocol

One WebSocket at `/ws?session=<id>`. Reconnecting with the same id within 120 s resumes the conversation.

| direction | frame | content |
|---|---|---|
| client → server | binary `0x01` | 16-byte header `<B3xId>` (kind, seq, client ms) + PCM16 mono 16 kHz, 20 ms |
| client → server | binary `0x02` | same header + one JPEG frame |
| server → client | binary `0x11` | header `<B3xIII>` (kind, response id, seq, sample rate) + PCM16 speech |
| both | text JSON | `hello`, `playback` (started / drained / stopped + played_ms), `text`, `reset`, `stats`; server → `ready`, `state`, `vad`, `speech`, `transcript`, `user_turn`, `response.text`, `response.done`, `interrupt`, `keyframe`, `caption`, `video.rate`, `metrics` |

## Configuration

Settings come from environment variables or a `.env` file, named `<SECTION>_<FIELD>` after [vagent/config.py](vagent/config.py) ([.env.example](.env.example)). The most useful ones:

| variable | default | |
|---|---|---|
| `LLM_BACKEND` / `LLM_MODEL` | `ollama` / `qwen2.5:1.5b` | `anthropic` (`claude-opus-5-5`), `openai` (any compatible endpoint), `echo` |
| `VISION_MODE` / `VISION_MODEL` | `caption` / `moondream` | `image`, `hybrid`, `off` |
| `ASR_BACKEND` | `parakeet` | `moonshine`, `kroko` (streaming) |
| `TURN_ENDPOINT_MS` | `300` | silence that ends a turn |
| `VAD_THRESHOLD` / `VAD_BARGEIN_THRESHOLD` | `0.5` / `0.6` | |
| `TURN_VISUAL_WAIT_MS` / `TURN_ACK_AFTER_MS` | `3000` / `200` | |

## Metrics and profiling

* Each turn and barge-in is written to `runs/<session>.jsonl`, with every pipeline milestone measured from the end of the user's speech. `GET /api/metrics` aggregates them (p50/p90/p95).
* The browser shows the same timeline per turn.
* `GET /api/health` reports engine status, and `GET /api/config` the active configuration.

## Tests and benchmarks

```bash
make test            # 43 tests, ~1 min, no models needed (fake ASR, echo LLM, tone TTS)
make bench-offline   # VAD under noise (Silero vs energy) + frame-filter evaluation, ~30 s
make bench-live      # TTFAB + visual accuracy, then barge-in, against the real models
make report          # results/summary.md + charts
make demo            # demo/simulation_demo.mp4: scripted session recorded end to end
```

The live benchmarks and the demo use a headless client ([bench/client.py](bench/client.py)) that behaves like the browser. It streams recorded speech in real time, streams a synthetic webcam that follows the server's requested frame rate ([bench/scenes.py](bench/scenes.py)), and plays the answer audio on a virtual clock. All latencies are measured on the client from the true last sample of speech. The speech clips (macOS voices, several accents) are in `bench/assets/speech`. `make assets` regenerates them.

## Layout

```
vagent/            server package
  server.py        FastAPI app, WebSocket endpoint, session store
  session.py       per-connection wiring, outbox, control messages
  events.py        typed events + EventBus
  protocol.py      binary frame format
  audio/vad.py     Silero / energy VAD, audio timeline, segmenter
  asr.py           sherpa-onnx recognisers + per-session ASR worker
  llm.py           Ollama, Anthropic, OpenAI-compatible and echo clients
  tts.py           Piper and tone synthesisers, threaded streaming
  vision/          frame analysis, keyframe selector, visual memory, captioner
  pipeline/        turn manager, response job, chunker, conversation, audio output, metrics
web/               browser client (capture worklet, player, UI)
bench/             simulated client, synthetic camera, benchmarks, report, demo recorder
tests/             unit + end-to-end tests
scripts/           setup, model download, Ollama launcher, speech clip generator
results/           benchmark outputs (JSON, Markdown, charts)
```
