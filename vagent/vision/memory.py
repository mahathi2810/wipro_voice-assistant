"""Rolling visual memory: the keyframes we kept, their captions, and how they
are turned into a bounded amount of prompt context."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

from ..config import VisionConfig
from .frames import FrameInfo, cell_change, hamming, image_tokens, text_tokens


def similar(a: FrameInfo, b: FrameInfo) -> bool:
    """Same view for captioning purposes: near-identical hash and no changed cells."""
    return hamming(a.dhash, b.dhash) <= 4 and cell_change(a.thumb, b.thumb)[0] < 0.03


@dataclass
class Keyframe:
    id: int
    t: float
    reason: str
    jpeg: bytes                    # downscaled copy that models get to see
    width: int
    height: int
    info: FrameInfo
    change: float
    thumb_url: str = ""
    caption: str | None = None
    caption_ms: float | None = None
    reused_from: int | None = None
    captioned: asyncio.Event = field(default_factory=asyncio.Event)

    def set_caption(self, text: str, ms: float | None, reused_from: int | None = None) -> None:
        self.caption = text
        self.caption_ms = ms
        self.reused_from = reused_from
        self.captioned.set()


@dataclass
class VisualContext:
    text: str = ""
    images: list[bytes] = field(default_factory=list)
    text_tokens: int = 0
    image_tokens: int = 0
    latest_id: int | None = None
    latest_captioned: bool = True
    keyframes_used: list[int] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return self.text_tokens + self.image_tokens


class VisualMemory:
    def __init__(self, cfg: VisionConfig, backend: str) -> None:
        self.cfg = cfg
        self.backend = backend
        self.frames: deque[Keyframe] = deque(maxlen=cfg.memory_size)

    def add(self, kf: Keyframe) -> None:
        self.frames.append(kf)

    @property
    def latest(self) -> Keyframe | None:
        return self.frames[-1] if self.frames else None

    def similar_captioned(self, info: FrameInfo) -> Keyframe | None:
        """A previously captioned keyframe showing the same view (e.g. the user
        put the object down again) - its caption can be reused for free."""
        for kf in reversed(self.frames):
            if kf.caption and similar(kf.info, info):
                return kf
        return None

    def context(self, t: float, mode: str, attach_latest: bool = False, changing: bool = False) -> VisualContext:
        """Build the visual part of the prompt under a fixed budget.

        caption mode : the last `caption_context` captions, newest last.
        image mode   : the newest `max_images` keyframes as images.
        hybrid       : captions, plus the newest keyframe as an image when
                       `attach_latest` (visual question / caption not ready).
        `changing`: something is moving in front of the camera right now, so even
        the newest description is no longer the current view.
        """
        ctx = VisualContext()
        if mode == "off" or not self.frames:
            return ctx
        latest = self.frames[-1]
        ctx.latest_id = latest.id
        ctx.latest_captioned = latest.caption is not None

        lines: list[str] = []
        if mode in ("caption", "hybrid"):
            captioned = [k for k in self.frames if k.caption][-self.cfg.caption_context:]
            for k in captioned:
                current = k is latest and not changing
                label = "current view" if current else f"{max(1, round(t - k.t))}s ago"
                lines.append(f"- {label}: {k.caption}")
                ctx.keyframes_used.append(k.id)
            if mode == "caption" and (changing or not ctx.latest_captioned):
                ctx.latest_captioned = False
                lines.append("- current view: (the scene just changed; no description yet)")

        images: list[Keyframe] = []
        if mode == "image":
            images = list(self.frames)[-self.cfg.max_images:]
        elif mode == "hybrid" and (attach_latest or not ctx.latest_captioned):
            images = [latest]
        if images:
            ages = ", ".join("current view" if k is latest else f"{max(1, round(t - k.t))}s ago" for k in images)
            lines.append(f"- attached camera image(s), oldest first: {ages}")
            ctx.images = [k.jpeg for k in images]
            ctx.image_tokens = sum(image_tokens(k.width, k.height, self.backend) for k in images)
            ctx.keyframes_used += [k.id for k in images if k.id not in ctx.keyframes_used]

        if lines:
            ctx.text = "Camera log (newest last):\n" + "\n".join(lines)
            ctx.text_tokens = text_tokens(ctx.text)
        return ctx
