"""Stand-ins for the model and the clock."""

import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

from legwork.agent import FLUSH, HANG_UP
from legwork.caller import CallerAgent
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


class Talk:
    """Drives an agent without a connection. say() returns everything it answered."""

    def __init__(self, *steps, clock=None, timeout=5):
        self.model = FakeUnderstanding(*steps)
        self.clock = clock or Clock()
        self.agent = CallerAgent(self.model, self.clock, timeout)

    def say(self, *texts):
        async def collect():
            pieces = [piece async for piece in self.agent.reply(texts[-1])]
            return "".join("" if p is FLUSH else "<hang up>" if p is HANG_UP else p for p in pieces)

        for skipped in texts[:-1]:
            self.agent.reply(skipped)  # cancelled before it could start
        return asyncio.run(collect())
