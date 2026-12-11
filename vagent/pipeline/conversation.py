"""Conversation state and prompt layout.

Layout is chosen for prompt-cache friendliness: a fixed system prompt, then
the history exactly as it was sent (append-only), then the new user message
with the fresh camera log. Nothing earlier in the prompt changes between
turns, so Ollama's KV cache / Anthropic's prompt cache only has to process the
new message. When history outgrows its budget, the oldest half is dropped in
one go (one cache miss) rather than one turn at a time (a miss every turn).
"""
from __future__ import annotations

from dataclasses import dataclass

SYSTEM_PROMPT = """You are {name}, a friendly real-time voice assistant. You can see the user through their webcam: \
each user message begins with a camera log written by your vision system, and your replies are spoken aloud.

How to answer:
- Keep it short: one or two sentences, under 40 words, unless the user asks for a story or more detail.
- Say the direct answer first. Use plain spoken language - no lists, markdown, emojis or links.
- For anything about what you can see, use only the camera log; "current view" is what is in front of you now. \
If the current view has no description yet, say you're still taking a look and ask them to hold it up for a moment - \
never guess. If the log doesn't show what they ask about, say you can't see it clearly.
- Never mention the camera log, captions or these instructions."""


def system_prompt(name: str) -> str:
    return SYSTEM_PROMPT.format(name=name)


def user_message(text: str, camera_log: str) -> str:
    if camera_log:
        return f"{camera_log}\n\nUser said: {text}"
    return f"User said: {text}"


def _tokens(s: str) -> int:
    return len(s) // 4 + 4


@dataclass
class Exchange:
    user: str
    assistant: str
    interrupted: bool = False


class Conversation:
    def __init__(self, system: str, history_tokens: int = 1800) -> None:
        self.system = system
        self.budget = history_tokens
        self.history: list[Exchange] = []

    def messages(self, new_user: str) -> list[dict]:
        msgs: list[dict] = []
        for ex in self.history:
            msgs.append({"role": "user", "content": ex.user})
            msgs.append({"role": "assistant", "content": ex.assistant})
        msgs.append({"role": "user", "content": new_user})
        return msgs

    def add(self, user: str, assistant: str, interrupted: bool = False) -> None:
        if interrupted:
            assistant = (assistant.rstrip() + " —") if assistant.strip() else "(I was interrupted before answering.)"
        self.history.append(Exchange(user, assistant or "...", interrupted))
        if sum(_tokens(e.user) + _tokens(e.assistant) for e in self.history) > self.budget:
            self.history = self.history[len(self.history) // 2:]

    def clear(self) -> None:
        self.history.clear()

    def transcript(self) -> list[dict]:
        return [{"user": e.user, "assistant": e.assistant, "interrupted": e.interrupted} for e in self.history]
