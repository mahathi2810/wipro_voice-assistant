"""Wire format between the browser (or the benchmark client) and the server.

One WebSocket carries everything:

* binary frames for media, each with a fixed 16-byte little-endian header
    client -> server  [u8 kind][3 pad][u32 seq][f64 client_ts_ms] + payload
        kind 0x01  audio: PCM16 mono 16 kHz, normally 20 ms (320 samples)
        kind 0x02  video: one JPEG frame
    server -> client  [u8 kind][3 pad][u32 response_id][u32 seq][u32 sample_rate] + PCM16
        kind 0x11  agent speech audio
  The 16-byte header keeps the PCM payload 2-byte aligned so the browser can
  view it as an Int16Array without copying.

* text frames for control, JSON objects with a "type" field (see README).
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

AUDIO_IN = 0x01
VIDEO_IN = 0x02
AUDIO_OUT = 0x11

_IN = struct.Struct("<B3xId")
_OUT = struct.Struct("<B3xIII")
HEADER_SIZE = 16
assert _IN.size == HEADER_SIZE and _OUT.size == HEADER_SIZE

SAMPLE_RATE = 16000


@dataclass(slots=True)
class MediaPacket:
    kind: int
    seq: int
    client_ts: float
    payload: bytes


class ProtocolError(ValueError):
    pass


def encode_media(kind: int, seq: int, client_ts: float, payload: bytes) -> bytes:
    return _IN.pack(kind, seq & 0xFFFFFFFF, client_ts) + payload


def decode_media(data: bytes) -> MediaPacket:
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"short packet ({len(data)} bytes)")
    kind, seq, ts = _IN.unpack_from(data)
    if kind not in (AUDIO_IN, VIDEO_IN):
        raise ProtocolError(f"unknown media kind 0x{kind:02x}")
    payload = data[HEADER_SIZE:]
    if kind == AUDIO_IN and len(payload) % 2:
        raise ProtocolError("odd-length PCM16 payload")
    return MediaPacket(kind, seq, ts, payload)


def encode_audio_out(response_id: int, seq: int, sample_rate: int, pcm: bytes) -> bytes:
    return _OUT.pack(AUDIO_OUT, response_id, seq, sample_rate) + pcm


def decode_audio_out(data: bytes) -> tuple[int, int, int, bytes]:
    kind, rid, seq, sr = _OUT.unpack_from(data)
    if kind != AUDIO_OUT:
        raise ProtocolError(f"not an audio packet: 0x{kind:02x}")
    return rid, seq, sr, data[HEADER_SIZE:]


def dumps(msg: dict) -> str:
    return json.dumps(msg, separators=(",", ":"), default=_default)


def _default(o):
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")
