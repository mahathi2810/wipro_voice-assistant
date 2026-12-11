"""Per-session vision pipeline: frame filter -> keyframes -> background captions.

Captioning is decoupled from the conversation: a vision-language model
describes each new keyframe in the background, so by the time the user finishes
a sentence the reply model usually only needs ~60 tokens of text about the
scene instead of several hundred image tokens - that is what keeps the local
time-to-first-audio low. When the scene changed too recently for a caption to
be ready and the question is about what the camera sees, the turn manager waits
for that caption (bounded), or attaches the image directly in hybrid mode.
"""
from __future__ import annotations

import asyncio
import logging
import re

from ..config import VisionConfig
from ..events import (EventBus, KeyframeAdded, KeyframeCaptioned, Metrics, VideoFrame,
                      VideoRate)
from ..llm import LLMClient, LLMRequest
from ..util import TaskGroup, now
from .frames import analyze, image_tokens, model_image, thumbnail_url
from .memory import Keyframe, VisualContext, VisualMemory, similar
from .selector import KeyframeSelector, RateController

log = logging.getLogger("vagent.vision")

CAPTION_PROMPT = (
    "Describe this webcam frame in one or two sentences. Mention what the person is holding or "
    "showing, the main objects and their colours, and quote any readable text exactly."
)
# Tiny captioners (moondream) were trained on short instructions and derail on long ones.
SIMPLE_CAPTION_PROMPT = "Describe this image."
_LEADIN = re.compile(r"^(the|this) (image|picture|frame|photo)( shows| depicts| features| displays| is of)?\s*", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+")


def caption_prompt(model: str, override: str = "") -> str:
    if override:
        return override
    return SIMPLE_CAPTION_PROMPT if "moondream" in model.lower() else CAPTION_PROMPT


def tidy_caption(text: str, max_sentences: int = 2) -> str:
    """Drop boilerplate lead-ins and cut to whole sentences (captions are capped by max_tokens)."""
    text = " ".join(text.split())
    sentences = [s for s in _SENT.split(text) if s]
    if len(sentences) > 1 and not re.search(r"[.!?][\"')]*$", sentences[-1]):
        sentences = sentences[:-1]                  # drop a sentence cut off mid-way
    text = " ".join(sentences[:max_sentences])
    text = _LEADIN.sub("", text)
    return text[:1].upper() + text[1:] if text else text

VISUAL_INTENT = re.compile(
    r"\b(see|seeing|look|looking|looks|show|showing|shown|hold|holding|held|this|these|"
    r"camera|colou?r|wear|wearing|read|written|write|writing|sign|card|note|picture|image|"
    r"front of|behind|background|room|hand|face|shirt|shape|how many|count|what is it|"
    r"what's it|object|thing)\b",
    re.I,
)


def is_visual(text: str) -> bool:
    return bool(VISUAL_INTENT.search(text))


class Captioner:
    """Background worker that keeps the newest keyframe described.

    Latest-wins: if keyframes arrive faster than the model can caption them,
    intermediate ones are skipped. `hold()` keeps new captions from starting
    while the reply model is generating (they share the GPU); `preempt()`
    aborts the one in flight.
    """

    def __init__(self, client: LLMClient | None, cfg: VisionConfig, bus: EventBus, memory: VisualMemory) -> None:
        self.client = client
        self.cfg = cfg
        self.prompt = caption_prompt(cfg.model, cfg.prompt)
        self.bus = bus
        self.memory = memory
        self._next: Keyframe | None = None
        self._wake = asyncio.Event()
        self._holds = 0
        self._gate = asyncio.Event()
        self._gate.set()
        self._inflight: asyncio.Task | None = None
        self.inflight_kf: Keyframe | None = None
        self._aliases: dict[int, list[Keyframe]] = {}
        self.captions = 0
        self.reused = 0
        self.preempted = 0
        self.total_ms = 0.0

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def submit(self, kf: Keyframe) -> None:
        prior = self.memory.similar_captioned(kf.info)
        if prior is not None and prior is not kf:
            self._copy(prior, kf)
            return
        # Same view as the one being described right now (or queued): share that
        # caption instead of describing the scene twice.
        for source in (self.inflight_kf, self._next):
            if source is not None and source.caption is None and similar(source.info, kf.info):
                self._aliases.setdefault(source.id, []).append(kf)
                return
        inflight = self.inflight_kf
        self._next = kf
        self._wake.set()
        live = {k.id for k in (inflight, kf) if k is not None}
        for stale in [i for i in self._aliases if i not in live]:
            del self._aliases[stale]                     # their source was superseded
        if inflight is not None and kf.reason != "motion":
            # A settled view supersedes whatever is being described; finishing the
            # old caption would only delay the one the user is about to ask about.
            self.preempt()

    def prioritize(self, kf: Keyframe) -> None:
        """A visual question is waiting for `kf`: make sure it is next, now."""
        if kf.caption is not None or kf is self.inflight_kf or kf in self._aliases.get(getattr(self.inflight_kf, "id", -1), ()):
            return
        self._next = kf
        self._wake.set()
        self.preempt()

    def _copy(self, source: Keyframe, kf: Keyframe) -> None:
        kf.set_caption(source.caption or "", 0.0, reused_from=source.id)
        self.reused += 1
        self.bus.publish(KeyframeCaptioned(keyframe_id=kf.id, caption=kf.caption or "", latency_ms=0.0, reused=True))

    def hold(self) -> None:
        self._holds += 1
        self._gate.clear()

    def release(self) -> None:
        self._holds = max(0, self._holds - 1)
        if self._holds == 0:
            self._gate.set()

    def preempt(self) -> None:
        if self._inflight is not None and not self._inflight.done():
            self._inflight.cancel()

    async def run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            await self._gate.wait()
            kf, self._next = self._next, None
            if kf is None or kf.caption is not None:
                continue
            self.inflight_kf = kf
            log.info("caption start: keyframe %d (%s)", kf.id, kf.reason)
            self._inflight = asyncio.ensure_future(self._caption(kf))
            try:
                await self._inflight
            except asyncio.CancelledError:
                if self._inflight.cancelled() and not asyncio.current_task().cancelling():
                    self.preempted += 1
                    log.info("caption preempted: keyframe %d", kf.id)
                    if self._next is None:          # retry it once the GPU is free again
                        self._next = kf
                        self._wake.set()
                    continue
                raise
            except Exception as e:
                log.warning("caption failed: %s", e)
            finally:
                self.inflight_kf = None

    async def _caption(self, kf: Keyframe) -> None:
        t0 = now()
        req = LLMRequest(system="", messages=[{"role": "user", "content": self.prompt}],
                         images=[kf.jpeg], max_tokens=self.cfg.caption_max_tokens, temperature=0.0)
        text = tidy_caption(await self.client.complete(req))
        ms = (now() - t0) * 1000
        kf.set_caption(text, ms)
        log.info("caption done: keyframe %d in %.0f ms: %s", kf.id, ms, text[:80])
        self.captions += 1
        self.total_ms += ms
        self.bus.publish(KeyframeCaptioned(keyframe_id=kf.id, caption=text, latency_ms=ms, reused=False))
        for alias in self._aliases.pop(kf.id, []):
            self._copy(kf, alias)


class VisionPipeline:
    def __init__(self, cfg: VisionConfig, bus: EventBus, caption_client: LLMClient | None,
                 tasks: TaskGroup, token_backend: str) -> None:
        self.cfg = cfg
        self.bus = bus
        self.token_backend = token_backend
        self.selector = KeyframeSelector(cfg)
        self.rate = RateController(cfg)
        self.memory = VisualMemory(cfg, token_backend)
        use_captions = cfg.mode in ("caption", "hybrid") and caption_client is not None
        self.captioner = Captioner(caption_client if use_captions else None, cfg, bus, self.memory)
        if self.captioner.enabled:
            tasks.spawn(self.captioner.run(), name="captioner")
        self._next_id = 0
        self._keyframe_added = asyncio.Event()
        self.user_speaking = False
        # stats
        self.frames_in = 0
        self.bytes_in = 0
        self.analyze_ms = 0.0
        self.keyframes = 0
        self.tokens_sent = 0           # visual tokens actually put into prompts
        self.turns_with_vision = 0
        self._first_t: float | None = None
        self._last_t = 0.0
        self._max_side_px = (640, 480)
        bus.subscribe(VideoFrame, self.on_frame)

    # -- ingestion ---------------------------------------------------------
    def on_frame(self, ev: VideoFrame) -> None:
        if self.cfg.mode == "off":
            return
        t0 = now()
        try:
            info = analyze(ev.jpeg)
        except Exception as e:
            log.debug("bad frame: %s", e)
            return
        self.frames_in += 1
        self.bytes_in += len(ev.jpeg)
        self._first_t = self._first_t or ev.t
        self._last_t = ev.t
        self._max_side_px = (info.width, info.height)
        decision = self.selector.update(info, ev.jpeg, ev.t)
        self.analyze_ms += (now() - t0) * 1000
        if decision is not None:
            self._add_keyframe(decision)
        busy = (self.user_speaking or self.selector.state == KeyframeSelector.SETTLING
                or self.selector.last_motion >= self.selector.motion_threshold)
        fps = self.rate.update(ev.t, busy=busy)
        if fps is not None:
            self.bus.publish(VideoRate(fps=fps, reason="active" if busy else "idle"))

    def _add_keyframe(self, d) -> None:
        jpeg, w, h = model_image(d.jpeg, self.cfg.image_max_side)
        self._next_id += 1
        kf = Keyframe(id=self._next_id, t=d.t, reason=d.reason, jpeg=jpeg, width=w, height=h,
                      info=d.info, change=d.change, thumb_url=thumbnail_url(d.jpeg))
        self.memory.add(kf)
        self._keyframe_added.set()
        self.keyframes += 1
        self.bus.publish(KeyframeAdded(keyframe=kf))
        if self.captioner.enabled:
            self.captioner.submit(kf)

    def on_speech_start(self) -> None:
        self.user_speaking = True
        self.selector.urgent = True
        fps = self.rate.update(now(), busy=True)
        if fps is not None:
            self.bus.publish(VideoRate(fps=fps, reason="speech"))

    def on_speech_end(self) -> None:
        self.user_speaking = False
        self.selector.urgent = False

    # -- context for a turn ------------------------------------------------
    SETTLE_WAIT_S = 3.0   # a scene that has been "changing" longer than this is just a busy scene

    def changing(self, t: float | None = None) -> bool:
        """Something moved in front of the camera moments ago and the selector is
        still waiting for it to settle into a keyframe."""
        sel = self.selector
        t = now() if t is None else t
        return sel.state == KeyframeSelector.SETTLING and t - sel.settling_since < self.SETTLE_WAIT_S

    def pending_caption(self) -> Keyframe | None:
        latest = self.memory.latest
        if latest is None or latest.caption is not None or not self.captioner.enabled:
            return None
        return latest

    def view_pending(self) -> bool:
        """The current view has no description yet (or is still being formed)."""
        return self.captioner.enabled and (self.changing() or self.pending_caption() is not None)

    async def wait_view(self, timeout_s: float) -> bool:
        """Wait (bounded) until the current view is settled and described."""
        deadline = now() + timeout_s
        while self.changing() and now() < deadline:
            self._keyframe_added.clear()
            try:
                await asyncio.wait_for(self._keyframe_added.wait(), min(0.1, max(0.0, deadline - now())))
            except asyncio.TimeoutError:
                pass
        kf = self.pending_caption()
        if kf is None:
            return not self.changing()
        return await self.wait_caption(kf, max(0.0, deadline - now()))

    async def wait_caption(self, kf: Keyframe, timeout_s: float) -> bool:
        self.captioner.prioritize(kf)
        try:
            await asyncio.wait_for(kf.captioned.wait(), timeout_s)
            return True
        except asyncio.TimeoutError:
            return False

    def context(self, *, visual_question: bool) -> VisualContext:
        mode = self.cfg.mode
        ctx = self.memory.context(now(), mode, attach_latest=visual_question, changing=self.changing())
        if ctx.tokens:
            self.tokens_sent += ctx.tokens
            self.turns_with_vision += 1
        return ctx

    def stats(self) -> dict:
        dur = max(1e-6, self._last_t - (self._first_t or self._last_t))
        w, h = self._max_side_px
        per_image = image_tokens(min(w, self.cfg.image_max_side), min(h, self.cfg.image_max_side), self.token_backend)
        # Baselines a naive pipeline would pay: every received frame, or 1 fps uniform sampling.
        naive_all = self.frames_in * per_image
        naive_1fps = int(dur) * per_image
        model_images = self.captioner.captions if self.captioner.enabled else self.keyframes
        return {
            "frames_in": self.frames_in,
            "bytes_in": self.bytes_in,
            "avg_fps_in": round(self.frames_in / dur, 2) if self.frames_in > 1 else 0,
            "requested_fps": self.rate.fps,
            "keyframes": self.keyframes,
            "keep_ratio": round(self.keyframes / self.frames_in, 4) if self.frames_in else 0,
            "captions": self.captioner.captions,
            "captions_reused": self.captioner.reused,
            "captions_preempted": self.captioner.preempted,
            "avg_caption_ms": round(self.captioner.total_ms / self.captioner.captions, 1) if self.captioner.captions else None,
            "avg_analyze_ms": round(self.analyze_ms / self.frames_in, 2) if self.frames_in else None,
            "vlm_images": model_images,
            "vlm_image_tokens": model_images * per_image,
            "prompt_visual_tokens": self.tokens_sent,
            "naive_tokens_all_frames": naive_all,
            "naive_tokens_1fps": naive_1fps,
            "duration_s": round(dur, 1),
        }

    def publish_stats(self) -> None:
        self.bus.publish(Metrics(kind="vision", data=self.stats()))
