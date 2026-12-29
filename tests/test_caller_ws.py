"""The caller agent over the real /ws endpoint."""

import asyncio
import logging
import os
import subprocess
import sys

import pytest
from fakes import NOW, FakeFanOut, FakeUnderstanding, reading, timing
from test_caller import FIRST, FRIDAY, READ_FRIDAY, READ_TOMORROW, complete
from test_ws import dial, prompt, run

from legwork.agent import GREETING
from legwork.app import create_app
from legwork.caller import APOLOGY, CONFIRMED, CallerAgent

HANG = FakeUnderstanding.HANG


def app_with(*models, timeout=5):
    """The first call gets the first model, and so on."""
    waiting = list(models)
    return create_app(lambda: CallerAgent(waiting.pop(0), lambda: NOW, FakeFanOut(), timeout, timeout))


def test_a_whole_call():
    async def scenario(address):
        async with dial(address) as caller:
            assert await caller.start() == [GREETING]
            await caller.send(prompt(FIRST))
            assert await caller.reply() == [READ_TOMORROW]
            await caller.send(prompt("Yes"))
            assert await caller.reply() == [CONFIRMED]
            await caller.send(prompt("Goodbye"))
            assert await caller.reply() == ["Goodbye."]
            assert await caller.receive() == {"type": "end"}

    run(scenario, app_with(FakeUnderstanding(complete())))


def test_two_quick_prompts_lose_nothing():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt("I need a plumber for a burst pipe"))
            await model.started.wait()
            await caller.send(prompt("for tomorrow morning"))
            [line] = await caller.reply()
            assert line.startswith("You need a plumber tomorrow morning for a burst pipe.")
            assert model.cancelled.is_set()
            said = [turn.text for turn in model.calls[1] if turn.speaker == "caller"]
            assert said == ["I need a plumber for a burst pipe", "for tomorrow morning"]
            await caller.send(prompt("Yes"))
            assert await caller.reply() == [CONFIRMED]

    when = timing("tomorrow", "for tomorrow morning", part="morning")
    model = FakeUnderstanding(HANG, reading(problem="a burst pipe", words="burst pipe", when=when))
    run(scenario, app_with(model))


def test_one_moment_arrives_before_the_retry_finishes():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt(FIRST))
            assert await caller.receive() == {"type": "text", "token": "One moment. ", "last": False}
            await model.started.wait()
            assert not model.release.is_set()
            model.release.set()
            # reply() stops at the first last: true. The next reply shows that there was only one.
            assert await caller.reply() == [READ_TOMORROW]
            await caller.send(prompt("Yes"))
            assert await caller.reply() == [CONFIRMED]

    model = FakeUnderstanding(OSError(), HANG, complete())
    run(scenario, app_with(model))


def test_two_failures_leave_the_call_open():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt(FIRST))
            assert await caller.reply() == ["One moment. ", APOLOGY]
            await caller.send(prompt("Tomorrow morning."))
            assert await caller.reply() == [READ_TOMORROW]

    run(scenario, app_with(FakeUnderstanding(HANG, HANG, complete()), timeout=0.01))


def test_hanging_up_cancels_the_model_call(caplog):
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt(FIRST))
            await model.started.wait()
        await model.cancelled.wait()
        while app.state.sessions:
            await asyncio.sleep(0)
        assert "legwork-speaking" not in [task.get_name() for task in asyncio.all_tasks()]

    model = FakeUnderstanding(HANG)
    app = app_with(model)
    run(scenario, app)
    assert not [r for r in caplog.records if r.exc_info or r.levelno >= logging.ERROR]


def test_two_calls_keep_separate_briefs():
    async def scenario(address):
        async with dial(address) as first, dial(address) as second:
            await first.start()
            await second.start()
            await first.send(prompt(FIRST))
            await slow.started.wait()
            await second.send(prompt("Friday morning, my kitchen tap is leaking"))
            assert await second.reply() == [READ_FRIDAY]
            slow.release.set()
            assert await first.reply() == [READ_TOMORROW]
            await second.send(prompt("Yes"))
            assert await second.reply() == [CONFIRMED]
            confirmed = [session._agent.confirmed for session in app.state.sessions]
            assert sorted(brief is not None for brief in confirmed) == [False, True]
            assert [brief.when.day.day for brief in confirmed if brief] == [1]

    slow = FakeUnderstanding(HANG, complete())
    app = app_with(slow, FakeUnderstanding(complete(FRIDAY)))
    run(scenario, app)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"GEMINI_API_KEY": " "}, 'GEMINI_API_KEY is not set. See "Running it" in the README.'),
        (
            {"GEMINI_API_KEY": "made-up", "LEGWORK_TIMEZONE": "Mars/Base"},
            "LEGWORK_TIMEZONE is not a known time zone: Mars/Base",
        ),
    ],
)
def test_the_server_refuses_to_start_with_one_clear_line(settings, message):
    server = subprocess.run(
        [sys.executable, "-m", "uvicorn", "legwork.app:app", "--port", "0"],
        env=os.environ | settings,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert server.returncode != 0
    assert message in server.stderr and "Traceback" not in server.stderr
