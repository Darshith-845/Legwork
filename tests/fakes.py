"""Stand-ins for the model and the clock."""

import asyncio
import re
import selectors
from datetime import datetime
from zoneinfo import ZoneInfo

from legwork.agent import FLUSH, HANG_UP
from legwork.caller import CallerAgent
from legwork.listening import LineReading
from legwork.understanding import Reading

KOLKATA = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 30, 10, 0, tzinfo=KOLKATA)  # a Wednesday, so Friday is in the next year


def at(day, hour, minute=0, month=12, year=2026):
    return datetime(year, month, day, hour, minute, tzinfo=KOLKATA)


def timing(day="none", words=None, *, dom=None, month=None, year=None, part="none", after=None, before=None):
    """after and before are (hour, minute, half)."""

    def clock(said):
        return said and dict(zip(("hour", "minute", "half"), said))

    return {
        "day": day,
        "day_words": words,
        "day_of_month": dom,
        "month": month,
        "year": year,
        "part": part,
        "after": clock(after),
        "before": clock(before),
    }


def reading(topic="plumbing", problem=None, words=None, when=None, answer="none"):
    return Reading.model_validate(
        {"topic": topic, "problem": problem, "problem_words": words, "when": when or timing(), "answer": answer}
    )


class FakeUnderstanding:
    """Gives out the steps in order. A step is a Reading, an exception to raise, or HANG to wait for release."""

    HANG = object()

    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls = []  # the turns given to each call
        self.started = asyncio.Event()  # set when a call hangs
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def understand(self, turns):
        self.calls.append(turns)
        step = self.steps.pop(0)
        if step is self.HANG:
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class Clock:
    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


class FakeFanOut:
    """Remembers each start. A test sets legs to what the snapshot should show."""

    def __init__(self):
        self.started = []  # (problem, when) for each start
        self.legs = ()

    def start(self, problem, when):
        self.started.append((problem, when))

    def snapshot(self):
        return self.legs

    async def stop(self):
        pass


class Talk:
    """Drives an agent without a connection. say() returns everything it answered."""

    def __init__(self, *steps, clock=None, timeout=5):
        self.model = FakeUnderstanding(*steps)
        self.clock = clock or Clock()
        self.legs = FakeFanOut()
        self.agent = CallerAgent(self.model, self.clock, self.legs, timeout, timeout)

    def say(self, *texts):
        async def collect():
            pieces = [piece async for piece in self.agent.reply(texts[-1])]
            return "".join("" if p is FLUSH else "<hang up>" if p is HANG_UP else p for p in pieces)

        for skipped in texts[:-1]:
            self.agent.reply(skipped)  # cancelled before it could start
        return asyncio.run(collect())


class _JumpingSelector(selectors.DefaultSelector):
    """Instead of waiting for a timer, moves the clock on to it."""

    now = 0.0

    def select(self, timeout=None):
        assert timeout is not None, "every task is waiting, and no timer will wake one"
        self.now += max(0, timeout)
        return super().select(0)


class _JumpingLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        self._jumping = _JumpingSelector()
        super().__init__(self._jumping)

    def time(self):
        return self._jumping.now


def run_fast(scenario):
    """Runs a coroutine on a loop where time passes only in jumps, so nothing really waits. No real I/O works in it."""
    with asyncio.Runner(loop_factory=_JumpingLoop) as runner:
        return runner.run(scenario)


def line_reading(kind="answer", *, digit=None, slot=None, day="none", price=None, extras=None):
    """digit, price and extras are (number, words), slot is ((hour, minute, half), words). Extras of 0 means none."""
    time, slot_words = slot or (None, None)
    return LineReading.model_validate(
        {
            "kind": kind,
            "repairs_digit": digit and digit[0],
            "repairs_words": digit and digit[1],
            "slot_day": day,
            "slot_time": time and dict(zip(("hour", "minute", "half"), time)),
            "slot_words": slot_words,
            "price": price and price[0],
            "price_words": price and price[1],
            "extras": "unsaid" if extras is None else "some" if extras[0] else "none",
            "extras_amount": extras[0] or None if extras else None,
            "extras_words": extras and extras[1],
        }
    )


def right_reading(text):
    """What a perfect model would return for a demo plumber's line."""
    if "Press 2" in text:
        return line_reading("menu", digit=(2, "Press 2 for repairs"))
    if "hold" in text:
        return line_reading("hold")
    if offer := re.search(r"I can come (tomorrow )?(at (\d+)(?::(\d+))? ([AP]M))\. The repair is ((\d+) rupees)", text):
        day, slot_words, hour, minute, half, price_words, price = offer.groups()
        return line_reading(
            slot=((int(hour), int(minute or 0), half.lower()), slot_words),
            day="tomorrow" if day else "none",
            price=(int(price), price_words),
        )
    if "350" in text:
        return line_reading(extras=(350, "a visit charge of 350 rupees"))
    if "nothing else to pay" in text:
        return line_reading(extras=(0, "nothing else to pay"))
    return line_reading("greeting")


class FakeListening:
    """Reads every line correctly, except where a leg has steps left.

    A step is RIGHT, a LineReading, an exception to raise, or HANG to wait for release and then read correctly.
    """

    HANG = object()
    RIGHT = object()

    def __init__(self, **steps):
        """Steps by the plumber's letter, such as A=[OSError()]."""
        self.steps = {f"Plumber {letter}": list(todo) for letter, todo in steps.items()}
        self.calls = []  # (plumber, lines, when on the loop's clock) for each request
        self.waiting = set()  # plumbers whose request hangs
        self.release = asyncio.Event()

    def requests(self, letter):
        return [call for call in self.calls if call[0] == f"Plumber {letter}"]

    async def listen(self, lines):
        name = asyncio.current_task().get_name().removeprefix("legwork-leg ")
        self.calls.append((name, lines, asyncio.get_running_loop().time()))
        steps = self.steps.get(name)
        step = steps.pop(0) if steps else self.RIGHT
        if step is self.HANG:
            self.waiting.add(name)
            try:
                await self.release.wait()
            finally:
                self.waiting.discard(name)
        elif isinstance(step, Exception):
            raise step
        elif step is not self.RIGHT:
            return step
        return right_reading(lines[-1].text)
