"""Runtime configuration, read from environment variables (and an optional .env).

Every knob has a sensible default for a laptop-local setup; see .env.example
for the documented list.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"



def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines, # comments; real env vars win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_dotenv()


def _get(name: str, default, cast=None):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    cast = cast or type(default)
    if cast is bool:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return cast(raw)


ASR_MODEL_DIRS = {
    "parakeet": "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8",
    "moonshine": "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
    "kroko": "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
}


@dataclass
class VADConfig:
    backend: str = "silero"              # silero | energy
    model_path: str = str(MODELS / "vad" / "silero_vad.onnx")
    threshold: float = 0.5               # speech prob needed to open a segment
    neg_threshold: float = 0.35          # prob below which a frame counts as silence (hysteresis)
    onset_ms: int = 64                   # consecutive speech needed to declare SpeechStarted
    stop_ms: int = 64                    # consecutive silence needed to declare SpeechStopped (= pause)
    preroll_ms: int = 300                # audio kept before the onset for the recogniser
    bargein_threshold: float = 0.6       # stricter threshold while the agent is talking (echo safety)
    bargein_onset_ms: int = 64           # speech needed to interrupt the agent


@dataclass
class TurnConfig:
    endpoint_ms: int = 300               # silence after speech that ends a turn
    endpoint_long_ms: int = 750          # ... when the transcript looks unfinished ("and", "the", "um")
    min_utterance_ms: int = 160          # shorter blips are ignored
    prefetch: bool = True                # start ASR+LLM+TTS speculatively at the first pause
    bargein: bool = True
    visual_wait_ms: int = 3000           # max wait for a fresh caption when the question is visual
    ack_after_ms: int = 200              # ... after this, say "let me take a look" while waiting (-1 = never)


@dataclass
class ASRConfig:
    backend: str = "parakeet"            # parakeet | moonshine | kroko
    model_dir: str = ""                  # override; defaults to models/asr/<ASR_MODEL_DIRS[backend]>
    threads: int = 2
    partial_interval_ms: int = 250       # how often partial transcripts are refreshed while speaking

    def resolved_dir(self) -> Path:
        if self.model_dir:
            return Path(self.model_dir)
        return MODELS / "asr" / ASR_MODEL_DIRS.get(self.backend, self.backend)


@dataclass
class LLMConfig:
    backend: str = "ollama"              # ollama | openai | anthropic | echo
    model: str = "qwen2.5:1.5b"
    base_url: str = ""                   # ollama: http://localhost:11434, openai-compatible: https://.../v1
    api_key: str = ""
    max_tokens: int = 160
    temperature: float = 0.6
    context_tokens: int = 4096           # ollama num_ctx (keep constant - changing it reloads the model)
    history_tokens: int = 1800           # conversation history budget before old turns are dropped
    effort: str = "low"                  # anthropic only: output_config.effort
    think: str = ""                      # ollama only: "false" to disable thinking on hybrid models
    vision: bool = False                 # ollama only: the chat model accepts images (image/hybrid mode)


@dataclass
class VisionConfig:
    mode: str = "caption"                # caption | image | hybrid | off
    backend: str = "ollama"              # captioner backend: ollama | openai | anthropic | none
    model: str = "moondream"
    base_url: str = ""
    api_key: str = ""
    idle_fps: float = 1.0                # requested capture rate when the scene is static
    active_fps: float = 5.0              # ... while something moves or the user is talking
    max_images: int = 2                  # images attached per turn in image/hybrid mode
    image_max_side: int = 448            # keyframes are downscaled to this before any model sees them
    caption_max_tokens: int = 40
    context_tokens: int = 1024           # captioner num_ctx: 729 image tokens + prompt + caption fit; 2048 costs ~0.3 GB more KV cache
    prompt: str = ""                     # caption prompt override (default depends on the model)
    memory_size: int = 12                # keyframes kept in the rolling visual memory
    caption_context: int = 3             # captions injected into each prompt
    change_threshold: float = 0.04       # fraction of grid cells that must change for a new keyframe
    heartbeat_s: float = 20.0            # refresh keyframe at least this often if anything changed


@dataclass
class TTSConfig:
    backend: str = "piper"               # piper | tone
    voice: str = str(MODELS / "tts" / "en_US-lessac-medium.onnx")
    length_scale: float = 1.0            # <1 speaks faster
    threads: int = 4                     # onnxruntime intra-op threads for the voice model
    first_chunk_words: int = 4           # first TTS chunk is cut early to get audio out fast
    max_chunk_words: int = 28


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    metrics_dir: str = str(ROOT / "runs")
    session_ttl_s: int = 120             # keep conversation for reconnects within this window
    assistant_name: str = "Iris"
    vad: VADConfig = field(default_factory=VADConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.host = _get("HOST", s.host)
        s.port = _get("PORT", s.port)
        s.log_level = _get("LOG_LEVEL", s.log_level)
        s.metrics_dir = _get("METRICS_DIR", s.metrics_dir)
        s.assistant_name = _get("ASSISTANT_NAME", s.assistant_name)
        _apply(s.vad, "VAD_")
        _apply(s.turn, "TURN_")
        _apply(s.asr, "ASR_")
        _apply(s.llm, "LLM_")
        _apply(s.vision, "VISION_")
        _apply(s.tts, "TTS_")
        # Provider keys under their conventional names work too.
        if s.llm.backend == "anthropic" and not s.llm.api_key:
            s.llm.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if s.llm.backend == "openai" and not s.llm.api_key:
            s.llm.api_key = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("GROQ_API_KEY", "")
        if s.vision.backend == "anthropic" and not s.vision.api_key:
            s.vision.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if s.vision.backend == "openai" and not s.vision.api_key:
            s.vision.api_key = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("GROQ_API_KEY", "")
        return s

    def public(self) -> dict:
        """Config as shown to the browser (no secrets)."""
        d = asdict(self)
        for section in ("llm", "vision"):
            d[section].pop("api_key", None)
        return d


def _apply(obj, prefix: str) -> None:
    for name, current in asdict(obj).items():
        setattr(obj, name, _get(prefix + name.upper(), current, type(current)))
