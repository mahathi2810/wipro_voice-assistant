# Real-time multimodal voice agent - common tasks.  `make help` lists them.
PY      ?= .venv/bin/python
LLM     ?= qwen2.5:1.5b
VLM     ?= moondream
REPS    ?= 3

.PHONY: help setup models ollama assets run run-offline test bench bench-offline bench-live report demo docker-up clean

help:            ## show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

setup:           ## everything: venv, Python deps, models, Ollama models (see scripts/setup.sh)
	bash scripts/setup.sh

.venv:
	python3 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt -r requirements-dev.txt

models: .venv    ## download VAD / ASR / TTS models into ./models (~400 MB)
	$(PY) scripts/download_models.py

ollama:          ## start Ollama with low-latency settings and pull the chat + caption models
	bash scripts/start_ollama.sh
	ollama pull $(LLM)
	ollama pull $(VLM)

assets: .venv    ## regenerate the benchmark speech clips (macOS `say`, else Piper)
	$(PY) scripts/make_assets.py

run: .venv       ## start the agent: http://127.0.0.1:8000
	$(PY) -m vagent

run-offline: .venv  ## start with no LLM / camera model (echo LLM) - checks audio plumbing only
	LLM_BACKEND=echo VISION_MODE=off $(PY) -m vagent

test: .venv      ## unit + end-to-end tests (no models needed, ~1 min)
	$(PY) -m pytest

bench: bench-offline bench-live report  ## all benchmarks + charts -> results/

bench-offline: .venv  ## VAD under noise + frame-filter evaluation (no server, ~30 s)
	$(PY) -m bench.eval_vad
	$(PY) -m bench.eval_frames

bench-live: .venv     ## TTFAB / accuracy and barge-in against the real models (~25 min)
	$(PY) -m bench.run_latency --reps $(REPS)
	$(PY) -m bench.run_bargein

report: .venv    ## tables + charts from results/*.json -> results/summary.md, results/*.png
	$(PY) -m bench.report

demo: .venv      ## record the simulated end-to-end demo -> demo/simulation_demo.mp4 (needs ffmpeg)
	$(PY) -m bench.make_demo_video

docker-up:       ## run agent + Ollama in containers (CPU only - see README)
	docker compose up --build

clean:           ## remove caches and per-session logs (keeps models and results)
	rm -rf runs .pytest_cache **/__pycache__
