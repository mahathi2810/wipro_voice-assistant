import numpy as np
import pytest

from vagent import protocol as P


def test_media_roundtrip():
    pcm = (np.arange(320) - 160).astype(np.int16).tobytes()
    pkt = P.decode_media(P.encode_media(P.AUDIO_IN, 7, 1234.5, pcm))
    assert (pkt.kind, pkt.seq, pkt.client_ts, pkt.payload) == (P.AUDIO_IN, 7, 1234.5, pcm)


def test_audio_out_roundtrip_and_alignment():
    pcm = np.ones(160, dtype=np.int16).tobytes()
    data = P.encode_audio_out(3, 9, 22050, pcm)
    assert len(data) == P.HEADER_SIZE + len(pcm) and P.HEADER_SIZE % 2 == 0   # Int16Array view in the browser
    assert P.decode_audio_out(data) == (3, 9, 22050, pcm)


@pytest.mark.parametrize("data", [b"", b"\x01\x00", P.encode_media(0x7F, 1, 0.0, b"x")])
def test_malformed_packets_are_rejected(data):
    with pytest.raises(P.ProtocolError):
        P.decode_media(data)


def test_seq_wraps_instead_of_overflowing():
    assert P.decode_media(P.encode_media(P.VIDEO_IN, 2 ** 32 + 5, 0.0, b"jpeg")).seq == 5
