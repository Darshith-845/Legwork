"""Decides what to say. Knows nothing about connections, tasks or interruption."""

from collections.abc import AsyncGenerator
from enum import Enum
from typing import Protocol


class Action(Enum):
    HANG_UP = "hang up"
    FLUSH = "flush"


# An agent yields this after its last piece of text to end the call.
HANG_UP = Action.HANG_UP

# An agent yields this to have the text so far sent at once. More text must follow, to end the reply.
FLUSH = Action.FLUSH

Pieces = AsyncGenerator[str | Action, None]


class Agent(Protocol):
    """Pieces are sent as they are, so they must carry their own spaces."""

    def greet(self) -> Pieces: ...

    def reply(self, text: str) -> Pieces: ...

    async def close(self) -> None:
        """The call has ended. Stop anything still running for it."""
        ...


GREETING = "Hi, this is Legwork. What do you need?"
