"""The conversations with the plumbers. The model only reads their lines; code chooses every action."""

import asyncio
import logging
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum

from .actions import Ask, HangUp, LegAction, LegQuestion, Press, Wait, words
from .brief import When
from .listening import Fact, Heard, Limiter, Line, Listening, ReadingFailed, check_line, read_line
from .plumbers import Plumber, demo_plumbers

log = logging.getLogger("uvicorn.error.legwork")

SILENCE_LIMIT = 10.0  # seconds without a line that count as being put on hold
HOLD_LIMIT = 60.0
TOTAL_LIMIT = 120.0
MAX_TRIES = 2  # for each question, and for a menu


class LegState(Enum):
    TALKING = "talking"
    ON_HOLD = "on hold"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class LegFacts:
    slot: Fact[datetime] | None = None
    price: Fact[int] | None = None
    extras: Fact[int] | None = None  # 0 means the plumber said there are none

    @property
    def total(self) -> int | None:
        return self.price.value + self.extras.value if self.price and self.extras else None


@dataclass(frozen=True)
class LegSnapshot:
    name: str
    state: LegState
    when: When  # what the caller asked for
    facts: LegFacts
    transcript: tuple[Line, ...]

    @property
    def fits(self) -> bool | None:
        """Whether the slot is inside the time the caller asked for. None if there is no slot."""
        return self.facts.slot and self.when.start <= self.facts.slot.value < self.when.end


class LegFailed(Exception):
    """Its message is a fixed reason, for the log."""


class Leg:
    """One conversation. It knows only the problem phrase and the time, so it has no name or number to leak."""

    def __init__(
        self,
        name: str,
        plumber: Plumber,
        problem: str,
        when: When,
        listening: Listening,
        limiter: Limiter,
        now: Callable[[], datetime],
    ) -> None:
        self.name = name
        self._plumber = plumber
        self._problem = problem
        self._when = when
        self._listening = listening
        self._limiter = limiter
        self._now = now
        self._state = LegState.TALKING
        self._facts = LegFacts()
        self._transcript: list[Line] = []
        self._asked: Counter[LegQuestion] = Counter()
        self._presses = 0
        self._hung_up = False

    def snapshot(self) -> LegSnapshot:
        return LegSnapshot(self.name, self._state, self._when, self._facts, tuple(self._transcript))

    async def run(self) -> None:
        """Ends as done or failed. Only cancelling it raises."""
        reason = None
        try:
            async with asyncio.timeout(TOTAL_LIMIT):
                await self._talk()
            if not (self._facts.slot or self._facts.price):
                reason = "no time and no price"
        except TimeoutError:
            reason = "took too long"
        except ReadingFailed:
            reason = "could not read a line"
        except LegFailed as error:
            reason = str(error)
        except Exception:
            log.exception("%s: unexpected error", self.name)
            reason = "unexpected error"
        self._state = LegState.FAILED if reason else LegState.DONE
        log.info("%s: %s", self.name, f"failed: {reason}" if reason else "done")
        if not self._hung_up:
            with suppress(Exception):  # the leg has failed already, perhaps because sending does
                await self._send(HangUp())

    async def _talk(self) -> None:
        ready = False  # whether the next line only shows that someone is ready to listen, so it needs no reading
        while True:
            await self._hear()
            heard = None if ready else await self._read()
            action = self._next(heard)
            await self._send(action)
            if isinstance(action, HangUp):
                return
            ready = isinstance(action, Press | Wait)

    async def _hear(self) -> None:
        """Adds the plumber's next line to the transcript. A long silence before it shows as a hold."""
        line = None
        if self._state is not LegState.ON_HOLD:
            try:
                async with asyncio.timeout(SILENCE_LIMIT):
                    line = await self._plumber.receive()
            except TimeoutError:
                self._state = LegState.ON_HOLD
        if line is None:
            try:
                async with asyncio.timeout(HOLD_LIMIT):
                    line = await self._plumber.receive()
            except TimeoutError:
                raise LegFailed("on hold too long") from None
        self._state = LegState.TALKING
        self._transcript.append(Line("plumber", line, self._now()))

    async def _read(self) -> Heard:
        lines = tuple(self._transcript)
        reading = await read_line(self._listening, self._limiter, self.name, lines)
        heard = check_line(reading, lines, self._when)
        if heard.kind != "menu":
            known = self._facts
            self._facts = replace(
                known,
                # The first value stays, or a visit charge misread as a price could replace the real one.
                slot=known.slot or heard.slot,
                price=known.price or heard.price,
                # "Nothing extra" counts only as an answer to our question. Before it, it is too easily assumed.
                extras=known.extras
                or (heard.extras if heard.extras and (heard.extras.value or self._asked[LegQuestion.EXTRAS]) else None),
            )
        return heard

    def _next(self, heard: Heard | None) -> LegAction:
        """The first rule that fits wins. heard is None if the line was not read."""
        facts = self._facts
        if heard and heard.kind == "hold":
            return Wait()
        if heard and heard.kind == "menu":
            if self._presses == MAX_TRIES:
                raise LegFailed("the menu came back")
            if heard.digit:
                return Press(heard.digit.value)
        if not (facts.slot and facts.price) and self._asked[LegQuestion.OFFER] < MAX_TRIES:
            return Ask(LegQuestion.OFFER, self._problem, self._when)
        # With neither a time nor a price the leg has failed, so extras no longer matter.
        if (facts.slot or facts.price) and not facts.extras and self._asked[LegQuestion.EXTRAS] < MAX_TRIES:
            return Ask(LegQuestion.EXTRAS, self._problem, self._when)
        return HangUp()

    async def _send(self, action: LegAction) -> None:
        """The only way out to a plumber."""
        if not isinstance(action, LegAction):
            raise TypeError(f"Not an action: {type(action).__name__}")
        text = words(action, self._now())
        if text:
            self._transcript.append(Line("legwork", text, self._now()))
        if isinstance(action, Ask):
            self._asked[action.question] += 1
        elif isinstance(action, Press):
            self._presses += 1
        elif isinstance(action, Wait):
            self._state = LegState.ON_HOLD
        elif isinstance(action, HangUp):
            self._hung_up = True
        await self._plumber.send(action)


class FanOut:
    """Owns the legs of one call. They are tasks of their own, so interrupting a reply does not touch them."""

    def __init__(
        self,
        listening: Listening,
        limiter: Limiter,
        now: Callable[[], datetime],
        plumbers: Callable[[Callable[[], datetime]], Mapping[str, Plumber]] = demo_plumbers,
    ) -> None:
        self._listening = listening
        self._limiter = limiter
        self._now = now
        self._plumbers = plumbers
        self._legs: list[Leg] = []
        self._tasks: dict[asyncio.Task[None], str] = {}  # includes replaced legs until they have ended

    def start(self, problem: str, when: When) -> None:
        """Replaces any legs still running. Not a coroutine, so that a caller can't be cancelled half-way."""
        self._cancel()
        self._legs = [
            Leg(name, plumber, problem, when, self._listening, self._limiter, self._now)
            for name, plumber in self._plumbers(self._now).items()
        ]
        for leg in self._legs:
            task = asyncio.create_task(leg.run(), name=f"legwork-leg {leg.name}")
            self._tasks[task] = leg.name
            task.add_done_callback(self._ended)

    def snapshot(self) -> tuple[LegSnapshot, ...]:
        return tuple(leg.snapshot() for leg in self._legs)

    async def finished(self) -> None:
        """Waits until every leg has ended."""
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def stop(self) -> None:
        """Once this returns, no leg is running."""
        self._cancel()
        await self.finished()

    def _cancel(self) -> None:
        for task in self._tasks:
            task.cancel()

    def _ended(self, task: asyncio.Task[None]) -> None:
        name = self._tasks.pop(task)
        if task.cancelled():
            log.info("%s: stopped", name)
