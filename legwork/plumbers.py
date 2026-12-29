"""The three demo plumbers: state machines with fixed lines. Nobody real is contacted."""

import asyncio
from collections import deque
from collections.abc import Callable
from datetime import datetime, time
from typing import Protocol

from .actions import Ask, HangUp, LegAction, LegQuestion, Press
from .brief import spoken_time

ANSWER_DELAY = 2.0  # seconds
HOLD_TIME = 20.0


class Plumber(Protocol):
    """The other end of a leg. A real phone call could take its place."""

    async def send(self, action: LegAction) -> None: ...

    async def receive(self) -> str:
        """The next line, once it is said. Cancelling this loses no line."""
        ...


class DemoPlumber:
    """Create it inside a running event loop: it starts answering at once."""

    slot: time
    price: int
    extras_line: str
    opening: str

    def __init__(self, now: Callable[[], datetime], delay: float = ANSWER_DELAY) -> None:
        self._now = now
        self._delay = delay
        self._lines: deque[tuple[float, str]] = deque()  # when each line is said, on the event loop's clock
        self._added = asyncio.Event()
        self._say(self.opening)

    async def send(self, action: LegAction) -> None:
        if isinstance(action, HangUp):
            self._lines.clear()
        elif isinstance(action, Ask):
            self._say(self._offer(action) if action.question is LegQuestion.OFFER else self.extras_line)

    async def receive(self) -> str:
        while not self._lines:
            self._added.clear()
            await self._added.wait()
        said_at, line = self._lines[0]
        await asyncio.sleep(said_at - asyncio.get_running_loop().time())
        self._lines.popleft()
        return line

    def _say(self, line: str, extra_delay: float = 0) -> None:
        said_at = asyncio.get_running_loop().time() + self._delay + extra_delay
        self._lines.append((said_at, line))
        self._added.set()

    def _offer(self, action: Ask) -> str:
        now = self._now()
        passed = datetime.combine(action.when.day, self.slot, now.tzinfo) <= now
        day = "tomorrow " if passed else ""
        at = spoken_time(self.slot.hour * 60 + self.slot.minute)
        return f"I can come {day}at {at}. The repair is {self.price} rupees."


class PlumberA(DemoPlumber):
    """Mentions the visit charge only when asked about extras."""

    slot = time(10)
    price = 400
    opening = "Plumber A, how can I help?"
    extras_line = "Yes, there is a visit charge of 350 rupees."


class PlumberB(DemoPlumber):
    """Answers with a menu, and repeats it until it gets the right digit."""

    slot = time(15)
    price = 600
    opening = "Press 1 for new bathrooms. Press 2 for repairs."
    extras_line = "No, there is nothing else to pay."
    _in_menu = True

    async def send(self, action: LegAction) -> None:
        if not self._in_menu:
            await super().send(action)
        elif action == Press(2):
            self._in_menu = False
            self._say("Plumber B, repairs. How can I help?")
        elif isinstance(action, Ask | Press):
            self._say(self.opening)


class PlumberC(DemoPlumber):
    """Puts the caller on hold, and hears nothing until the hold is over."""

    slot = time(11, 30)
    price = 500
    opening = "Please hold."
    extras_line = "No, nothing else to pay. That is the full price."
    back_line = "Thanks for waiting. Plumber C, how can I help?"

    def __init__(
        self, now: Callable[[], datetime], delay: float = ANSWER_DELAY, hold_time: float = HOLD_TIME
    ) -> None:
        super().__init__(now, delay)
        self._say(self.back_line, hold_time)

    async def send(self, action: LegAction) -> None:
        on_hold = any(line == self.back_line for _, line in self._lines)
        if isinstance(action, HangUp) or not on_hold:
            await super().send(action)


def demo_plumbers(
    now: Callable[[], datetime], delay: float = ANSWER_DELAY, hold_time: float = HOLD_TIME
) -> dict[str, Plumber]:
    return {
        "Plumber A": PlumberA(now, delay),
        "Plumber B": PlumberB(now, delay),
        "Plumber C": PlumberC(now, delay, hold_time),
    }
