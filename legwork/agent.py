"""Decides what to say. Knows nothing about connections, tasks or interruption."""

import re
from collections.abc import AsyncGenerator
from enum import Enum
from typing import Protocol


class Action(Enum):
    HANG_UP = "hang up"


# An agent yields this after its last piece of text to end the call.
HANG_UP = Action.HANG_UP

Pieces = AsyncGenerator[str | Action, None]


class Agent(Protocol):
    """Pieces are sent as they are, so they must carry their own spaces."""

    def greet(self) -> Pieces: ...

    def reply(self, text: str) -> Pieces: ...


GREETING = "Hi, this is Legwork. What do you need?"

LONG_REPLY = (
    "This is a long reply, so you have time to interrupt me. "
    "I will keep talking about nothing in particular. "
    "Imagine that three plumbers have just called back. "
    "The first can come at 10.30 tomorrow and charges by the hour. "
    "The second is cheaper, but only works in the afternoon. "
    "The third put me on hold and played some cheerful music. "
    "If you are still listening, you are very patient. "
    "That was the last sentence, so now it is your turn."
)


class EchoAgent:
    async def greet(self) -> Pieces:
        yield GREETING

    async def reply(self, text: str) -> Pieces:
        phrase = " ".join(re.sub(r"[^\w\s]", "", text).casefold().split())
        if phrase == "goodbye":
            yield "Goodbye."
            yield HANG_UP
            return
        answer = LONG_REPLY if phrase == "long reply" else f"You said: {text}"
        for word in re.findall(r"\s*\S+\s*", answer):
            yield word
