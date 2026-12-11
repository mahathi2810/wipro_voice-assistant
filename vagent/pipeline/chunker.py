"""Cut the LLM token stream into pieces the TTS can start on immediately.

The first piece is deliberately short - the first clause, or the first
`first_words` words - because the time to synthesise it sits directly on the
time-to-first-audio path. Later pieces follow sentence boundaries (better
prosody); they are synthesised while earlier audio is already playing.
"""
from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*\s")
_CLAUSE_END = re.compile(r"[,;:—–]\s")
_MD = re.compile(r"[*_#`>|~]+")
_URL = re.compile(r"https?://\S+")
_BULLET = re.compile(r"(^|\n)\s*(?:[-•]|\d+[.)])\s+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")
_WS = re.compile(r"\s+")


def speakable(text: str) -> str:
    """Strip formatting the synthesiser would read out literally."""
    text = _URL.sub("a link", text)
    text = _BULLET.sub(r"\1", text)
    text = _MD.sub("", text)
    text = _EMOJI.sub("", text)
    return _WS.sub(" ", text).strip()


class SpeechChunker:
    def __init__(self, first_words: int = 6, max_words: int = 28) -> None:
        self.first_words = first_words
        self.max_words = max_words
        self._buf = ""
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self._buf = self._buf[:cut], self._buf[cut:]
            piece = speakable(piece)
            if piece:
                out.append(piece)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        piece, self._buf = speakable(self._buf), ""
        if piece:
            self.emitted += 1
            return [piece]
        return []

    def _find_cut(self) -> int | None:
        buf = self._buf
        m = _SENTENCE_END.search(buf)
        if m and _words(buf[: m.end()]) >= 2:
            return m.end()
        first = self.emitted == 0
        m = _CLAUSE_END.search(buf)
        if m and _words(buf[: m.end()]) >= (2 if first else 10):
            return m.end()
        limit = self.first_words if first else self.max_words
        # only cut on whitespace we have already seen, so words are never split
        spaces = [i for i, ch in enumerate(buf) if ch.isspace()]
        complete_words = len(buf[: spaces[-1]].split()) if spaces else 0
        if complete_words >= limit:
            count = 0
            in_word = False
            for i, ch in enumerate(buf):
                if ch.isspace():
                    if in_word:
                        count += 1
                        if count == limit:
                            return i + 1
                    in_word = False
                else:
                    in_word = True
        return None


def _words(s: str) -> int:
    return len(s.split())
