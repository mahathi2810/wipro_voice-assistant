"""Synthetic webcam: renders a desk scene where a 'person' holds up objects.

Used by the frame-filter evaluation, the visual-QA benchmark and the simulated
demo. Scenes are simple on purpose - flat colours, big readable text - so the
ground truth is unambiguous, while the camera model adds the nuisances a real
webcam has: sensor noise, exposure flicker, small body sway, and objects that
slide into view over ~0.6 s with motion blur.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 640, 480

SCENES = {
    "empty": None,
    "red_ball": "a red ball",
    "card_42": "a white card with the number 42",
    "sign_pizza": "a sign that says PIZZA",
    "green_triangle": "a green triangle",
    "blue_mug": "a blue mug",
    "note_call_mom": "a yellow sticky note that says CALL MOM",
}


@lru_cache(maxsize=8)
def _font(size: int):
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/Library/Fonts/Arial Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=1)
def _background() -> Image.Image:
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    for y in range(H):                                # warm wall gradient
        c = int(200 - 40 * y / H)
        d.line([(0, y), (W, y)], fill=(c, c - 10, c - 25))
    d.rectangle([430, 40, 600, 200], fill=(170, 200, 230), outline=(240, 240, 240), width=6)  # window
    d.line([(515, 40), (515, 200)], fill=(240, 240, 240), width=4)
    d.rectangle([0, 360, W, H], fill=(120, 85, 60))   # desk
    d.rectangle([40, 300, 170, 365], fill=(60, 60, 70))  # laptop
    d.rectangle([50, 308, 160, 357], fill=(90, 110, 140))
    return im


def _person(d: ImageDraw.ImageDraw, dx: int) -> None:
    d.ellipse([255 + dx, 95, 385 + dx, 235], fill=(224, 182, 150))       # head
    d.pieslice([195 + dx, 230, 445 + dx, 520], 180, 360, fill=(70, 90, 120))  # shoulders
    d.ellipse([292 + dx, 150, 306 + dx, 162], fill=(40, 30, 30))          # eyes
    d.ellipse([334 + dx, 150, 348 + dx, 162], fill=(40, 30, 30))
    d.arc([295 + dx, 175, 345 + dx, 205], 20, 160, fill=(120, 60, 60), width=3)


def _object(d: ImageDraw.ImageDraw, name: str, cx: int, cy: int) -> None:
    if name == "red_ball":
        d.ellipse([cx - 60, cy - 60, cx + 60, cy + 60], fill=(210, 30, 30))
        d.ellipse([cx - 35, cy - 40, cx - 5, cy - 15], fill=(240, 120, 120))
    elif name == "card_42":
        d.rectangle([cx - 85, cy - 65, cx + 85, cy + 65], fill=(250, 250, 250), outline=(30, 30, 30), width=3)
        d.text((cx, cy), "42", font=_font(84), fill=(10, 10, 10), anchor="mm")
    elif name == "sign_pizza":
        d.rectangle([cx - 120, cy - 50, cx + 120, cy + 50], fill=(255, 255, 255), outline=(200, 20, 20), width=5)
        d.text((cx, cy), "PIZZA", font=_font(62), fill=(200, 20, 20), anchor="mm")
    elif name == "green_triangle":
        d.polygon([(cx, cy - 75), (cx - 80, cy + 60), (cx + 80, cy + 60)], fill=(30, 170, 60))
    elif name == "blue_mug":
        d.rectangle([cx - 50, cy - 60, cx + 40, cy + 60], fill=(30, 80, 200))
        d.ellipse([cx + 20, cy - 35, cx + 80, cy + 25], outline=(30, 80, 200), width=14)
        d.ellipse([cx - 50, cy - 70, cx + 40, cy - 50], fill=(20, 60, 160))
    elif name == "note_call_mom":
        d.rectangle([cx - 80, cy - 80, cx + 80, cy + 80], fill=(250, 225, 60))
        d.text((cx, cy - 25), "CALL", font=_font(44), fill=(20, 20, 20), anchor="mm")
        d.text((cx, cy + 28), "MOM", font=_font(44), fill=(20, 20, 20), anchor="mm")


@dataclass
class _Transition:
    name: str
    start: float
    prev: str


class SyntheticCamera:
    """Call `set_scene()` to change what is held up; `frame(t)` renders a JPEG."""

    ENTER_S = 0.6

    def __init__(self, scene: str = "empty", seed: int = 0, noise: float = 3.0, quality: int = 75) -> None:
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.quality = quality
        self._tr = _Transition(scene, -10.0, scene)

    @property
    def scene(self) -> str:
        return self._tr.name

    def set_scene(self, name: str, t: float) -> None:
        if name not in SCENES:
            raise KeyError(name)
        if name != self._tr.name:
            self._tr = _Transition(name, t, self._tr.name)

    def render(self, t: float) -> Image.Image:
        im = _background().copy()
        d = ImageDraw.Draw(im)
        sway = int(round(4 * math.sin(t * 1.3)))
        _person(d, sway)
        tr = self._tr
        p = min(1.0, max(0.0, (t - tr.start) / self.ENTER_S))
        moving = 0.0 < p < 1.0
        # the old object leaves downwards while the new one rises into view
        if tr.prev != "empty" and p < 1.0 and tr.prev != tr.name:
            _object(d, tr.prev, 320 + sway, int(330 + 260 * p))
        if tr.name != "empty":
            _object(d, tr.name, 320 + sway, int(590 - 260 * p))
        if moving:
            im = im.filter(ImageFilter.BoxBlur(2))
        return im

    def frame(self, t: float) -> bytes:
        im = self.render(t)
        a = np.asarray(im, dtype=np.float32)
        gain = 1.0 + 0.02 * math.sin(t * 0.7)                       # auto-exposure drift
        a = a * gain + self.rng.normal(0, self.noise, a.shape)        # sensor noise
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=self.quality)
        return buf.getvalue()


def still(scene: str, seed: int = 0) -> bytes:
    cam = SyntheticCamera(scene, seed=seed)
    return cam.frame(5.0)


if __name__ == "__main__":  # write one still per scene for a quick look
    import sys
    from pathlib import Path

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "scenes_preview")
    out.mkdir(exist_ok=True)
    for name in SCENES:
        (out / f"{name}.jpg").write_bytes(still(name))
    print(f"wrote {len(SCENES)} stills to {out}/")
