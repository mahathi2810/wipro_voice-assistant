# The agent server. Models for VAD / ASR / TTS are baked into the image;
# the LLM and captioner run in the `ollama` service (see docker-compose.yml).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py

COPY vagent ./vagent
COPY web ./web

ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s \
    CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["python", "-m", "vagent"]
