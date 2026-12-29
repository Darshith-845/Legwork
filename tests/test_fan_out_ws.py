"""The legs over the real /ws endpoint, with a model that reads every line correctly."""

import asyncio
import logging

import pytest
from fakes import NOW, FakeListening, FakeUnderstanding
from test_caller import FIRST, READ_TOMORROW, complete
from test_ws import INTERRUPT, dial, prompt, run

from legwork.app import create_app
from legwork.caller import CONFIRMED, CallerAgent
from legwork.legs import FanOut
from legwork.listening import Limiter
from legwork.plumbers import demo_plumbers

HOLDING_C = "Plumber C has me on hold."


class Server:
    """Plumbers answer at once, but C never comes back from its hold."""

    def __init__(self, listening=None):
        self.listening = listening or FakeListening()
        self.limiter = Limiter()
        self.fan_outs = []
        self.app = create_app(self.make_agent)

    def make_agent(self):
        def now():
            return NOW

        fan_out = FanOut(self.listening, self.limiter, now, lambda now: demo_plumbers(now, 0, hold_time=1000))
        self.fan_outs.append(fan_out)
        return CallerAgent(FakeUnderstanding(complete()), now, fan_out)

    async def until(self, states):
        while [leg.state.value for leg in self.fan_outs[-1].snapshot()] != states:
            await asyncio.sleep(0)


async def confirm(caller):
    await caller.start()
    await caller.send(prompt(FIRST))
    assert await caller.reply() == [READ_TOMORROW]
    await caller.send(prompt("Yes"))
    assert await caller.reply() == [CONFIRMED]


def leg_names():
    return {task.get_name() for task in asyncio.all_tasks() if "legwork" in task.get_name()}


@pytest.mark.parametrize("ending", ["hang up", "goodbye"])
def test_the_end_of_a_call_stops_every_leg(ending, caplog):
    async def scenario(address):
        async with dial(address) as caller:
            await confirm(caller)
            await server.until(["talking", "talking", "on hold"])
            assert len(leg_names()) == 3
            if ending == "goodbye":
                await caller.send(prompt("Goodbye"))
                assert await caller.reply() == ["Goodbye."]
                assert await caller.receive() == {"type": "end"}
        while server.app.state.sessions:
            await asyncio.sleep(0)
        assert leg_names() == set()
        for letter in "ABC":
            assert f"Plumber {letter}: stopped" in caplog.messages

    caplog.set_level(logging.INFO, "uvicorn.error.legwork")
    server = Server(FakeListening(A=[FakeListening.HANG], B=[FakeListening.HANG]))
    run(scenario, server.app)
    assert not [r for r in caplog.records if r.exc_info or r.levelno >= logging.ERROR]


def test_interrupting_does_not_stop_the_legs():
    async def scenario(address):
        async with dial(address) as caller:
            await confirm(caller)
            await caller.send(INTERRUPT)
            await server.until(["talking", "talking", "on hold"])
            await caller.send(prompt("Any news?"))
            assert await caller.reply() == [
                f"I'm still talking to Plumber A. I'm still talking to Plumber B. {HOLDING_C}"
            ]
            await caller.send(INTERRUPT)
            server.listening.release.set()
            await server.until(["done", "done", "on hold"])
            await caller.send(prompt("Any news?"))
            [line] = await caller.reply()
            assert line.startswith("Plumber A can come tomorrow at 10 AM, for 400 rupees plus 350 rupees extra, 750 ")
            assert line.endswith(HOLDING_C)

    server = Server(FakeListening(A=[FakeListening.HANG], B=[FakeListening.HANG]))
    run(scenario, server.app)


def test_two_calls_have_their_own_legs():
    async def scenario(address):
        async with dial(address) as second:
            async with dial(address) as first:
                await confirm(first)
                await confirm(second)
                assert len(leg_names()) == 3 and len(server.fan_outs) == 2
                assert len([t for t in asyncio.all_tasks() if t.get_name().startswith("legwork-leg")]) == 6
            while len(server.app.state.sessions) == 2:
                await asyncio.sleep(0)
            assert len([t for t in asyncio.all_tasks() if t.get_name().startswith("legwork-leg")]) == 3
            await server.until(["talking", "talking", "on hold"])

    server = Server(FakeListening(A=[FakeListening.HANG] * 2, B=[FakeListening.HANG] * 2))
    run(scenario, server.app)
