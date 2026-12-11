"""Cheap per-frame analysis used to decide which frames are worth a model's time.

Every incoming JPEG is decoded in the DCT domain at 1/4 or 1/8 scale (PIL
"draft" mode), which costs ~1 ms for a 640x480 frame, and reduced to:

* a 64x48 grey thumbnail, z-normalised so global exposure / white-balance
  drift from the webcam doesn't look like a scene change,
* a 64-bit difference hash for near-duplicate lookup,
* a sharpness score (variance of the Laplacian) to avoid picking motion-blurred
  frames as keyframes.

Scene change is measured per cell of an 8x6 grid: a cell "changed" when its
mean absolute z-difference exceeds a threshold. The fraction of changed cells
is robust to sensor noise (averaged away) yet sensitive to a small object
entering one region of the frame, which a single global difference is not.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

THUMB_W, THUMB_H = 64, 48
GRID_ROWS, GRID_COLS = 6, 8
CELL_THRESHOLD = 0.45     # mean |d| (luma z-units or scaled chroma) for a cell to count as changed
CHROMA_SCALE = 16.0       # Cb/Cr units per "1" - keeps white-balance drift below the threshold
SHIFT_TOLERANCE = 1       # thumbnail px (~10 px of a 640 px frame) of sway/wobble to ignore


@dataclass(slots=True)
class FrameInfo:
    thumb: np.ndarray      # (48, 64, 3) float32: z-normalised luma + scaled Cb, Cr
    dhash: int
    sharpness: float
    width: int
    height: int
    brightness: float


def analyze(jpeg: bytes) -> FrameInfo:
    im = Image.open(io.BytesIO(jpeg))
    width, height = im.size
    im.draft("YCbCr", (160, 120))                  # JPEG is YCbCr internally: no colour conversion
    ycc = im.convert("YCbCr")
    luma = ycc.getchannel(0)
    small = np.asarray(luma.resize((160, 120), Image.BILINEAR), dtype=np.float32)
    t = np.asarray(ycc.resize((THUMB_W, THUMB_H), Image.BOX), dtype=np.float32)
    y = t[..., 0]
    mu = float(y.mean())
    zy = (y - mu) / (float(y.std()) + 4.0)        # +4 keeps flat frames from exploding
    # Chroma matters: a red ball held in front of a blue shirt can have the same
    # brightness as the shirt and be invisible to a luma-only detector.
    chroma = (t[..., 1:] - 128.0) / CHROMA_SCALE
    thumb = np.concatenate([zy[..., None], chroma], axis=2)
    return FrameInfo(thumb, _dhash(luma), _sharpness(small), width, height, mu)


def _dhash(g: Image.Image) -> int:
    a = np.asarray(g.resize((9, 8), Image.BOX), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _sharpness(x: np.ndarray) -> float:
    lap = -4 * x[1:-1, 1:-1] + x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]
    return float(lap.var())


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def shift_tolerant_diff(a: np.ndarray, b: np.ndarray, r: int = SHIFT_TOLERANCE) -> np.ndarray:
    """|a - b| per pixel, minimised over shifts of b by up to r thumbnail pixels.

    People sway and webcams wobble by a few pixels; with a plain difference every
    high-contrast edge then lights up its cell. A new object cannot be explained
    by a small shift, so it still shows up in full.
    """
    if r <= 0:
        return np.abs(a - b)
    h, w = a.shape[:2]
    pb = np.pad(b, ((r, r), (r, r), (0, 0)), mode="edge")
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = np.abs(a - pb[r + dy:r + dy + h, r + dx:r + dx + w])
            best = d if best is None else np.minimum(best, d)
    return best


def cell_change(a: np.ndarray, b: np.ndarray, threshold: float = CELL_THRESHOLD) -> tuple[float, float]:
    """Return (fraction of grid cells that changed, mean |d| over the frame).

    Differences (shift-tolerant, see above) are averaged per cell and per
    channel (luma, Cb, Cr); a cell changed if any channel moved by more than
    `threshold` on average.
    """
    d = shift_tolerant_diff(a, b)
    cells = d.reshape(GRID_ROWS, THUMB_H // GRID_ROWS, GRID_COLS, THUMB_W // GRID_COLS, -1).mean(axis=(1, 3))
    return float((cells.max(axis=-1) > threshold).mean()), float(d[..., 0].mean())


def model_image(jpeg: bytes, max_side: int) -> tuple[bytes, int, int]:
    """Downscale a frame for a vision model (keyframes only, so ~5 ms is fine)."""
    im = Image.open(io.BytesIO(jpeg))
    im = im.convert("RGB")
    scale = min(1.0, max_side / max(im.size))
    if scale < 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue(), im.width, im.height


def thumbnail_url(jpeg: bytes, width: int = 160) -> str:
    im = Image.open(io.BytesIO(jpeg))
    im.draft("RGB", (width, width))
    im = im.convert("RGB")
    im.thumbnail((width, width))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=60)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def image_tokens(width: int, height: int, backend: str) -> int:
    """Rough prompt cost of one image for the given provider family."""
    if backend == "anthropic":
        return int(width * height / 750)
    # Qwen-VL / OpenAI-style: 28x28 px patches after 2x2 merging
    return int(np.ceil(width / 28) * np.ceil(height / 28))


def text_tokens(text: str) -> int:
    return max(1, len(text) // 4)
