"""Drives the real /ws endpoint, under uvicorn, with the JSON the page sends."""

import asyncio
import json
import logging
import re
import urllib.request
from contextlib import asynccontextmanager

import pytest
import uvicorn
from websockets.asyncio.client import connect

from legwork.agent import GREETING, HANG_UP
from legwork.app import create_app

SETUP = {
    "type": "setup",
    "sessionId": "VX" + "0" * 32,
    "accountSid": "AC" + "0" * 32,
    "parentCallSid": "",
    "callSid": "CA" + "0" * 32,
    "from": "+18005550100",
    "to": "+18005550101",
    "forwardedFrom": "",
    "callType": "PSTN",
    "callerName": "",
    "direction": "inbound",
    "callStatus": "RINGING",
    "customParameters": {},
}
INTERRUPT = {"type": "interrupt", "utteranceUntilInterrupt": "You said I need", "durationUntilInterruptMs": 460}


def prompt(text, last=True):
    return {"type": "prompt", "voicePrompt": text, "lang": "en-US", "last": last}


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
    async def greet(self):
        yield GREETING

    async def reply(self, text):
        phrase = " ".join(re.sub(r"[^\w\s]", "", text).casefold().split())
        if phrase == "goodbye":
            yield "Goodbye."
            yield HANG_UP
            return
        answer = LONG_REPLY if phrase == "long reply" else f"You said: {text}"
        for word in re.findall(r"\s*\S+\s*", answer):
            yield word

    async def close(self):
        pass


class PausingAgent:
    """Asked to "pause", it stops part-way through its reply until the test releases it."""

    def __init__(self):
        self.release = asyncio.Event()
        self.stopped = asyncio.Event()

    async def greet(self):
        yield "Hello."

    async def reply(self, text):
        if text != "pause":
            yield "Answer: "
            yield text
            return
        yield "one "
        yield "two "
        try:
            await self.release.wait()
        finally:
            self.stopped.set()
        yield "three "
        yield "four"

    async def close(self):
        pass


class Client:
    def __init__(self, ws):
        self.ws = ws

    async def send(self, message):
        await self.ws.send(message if isinstance(message, (str, bytes)) else json.dumps(message))

    async def receive(self):
        return json.loads(await self.ws.recv())

    async def reply(self):
        """The pieces of one reply, up to and including its `last: true`."""
        pieces = []
        while True:
            message = await self.receive()
            assert set(message) == {"type", "token", "last"} and message["type"] == "text", message
            pieces.append(message["token"])
            if message["last"]:
                return pieces

    async def start(self):
        await self.send(SETUP)
        return await self.reply()


@asynccontextmanager
async def serve(app):
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None, timeout_graceful_shutdown=1))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            assert not task.done(), "the server did not start"
            await asyncio.sleep(0.01)
        yield f"127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        await task


@asynccontextmanager
async def dial(address):
    async with connect(f"ws://{address}/ws") as ws:
        yield Client(ws)


def run(scenario, app):
    async def limited():
        async with asyncio.timeout(10), serve(app) as address:
            await scenario(address)

    asyncio.run(limited())


def test_page_and_javascript_are_served():
    async def scenario(address):
        def get(path):
            with urllib.request.urlopen(f"http://{address}{path}", timeout=5) as response:
                return response.headers["content-type"], response.read().decode()

        kind, page = await asyncio.to_thread(get, "/")
        assert kind.startswith("text/html") and "/static/harness.js" in page
        kind, script = await asyncio.to_thread(get, "/static/harness.js")
        assert "javascript" in kind and "startCall" in script

    run(scenario, create_app(EchoAgent))


def test_setup_produces_the_greeting():
    async def scenario(address):
        async with dial(address) as caller:
            assert "".join(await caller.start()) == GREETING
            # Nothing else belongs to the greeting: the next message is already the next reply.
            await caller.send(prompt("hi"))
            assert "".join(await caller.reply()) == "You said: hi"

    run(scenario, create_app(EchoAgent))


REQUIRED_SETUP = {key: SETUP[key] for key in ("type", "sessionId", "callSid")}


@pytest.mark.parametrize(
    "setup",
    [REQUIRED_SETUP, dict.fromkeys(SETUP) | REQUIRED_SETUP],
    ids=["other fields missing", "other fields null"],
)
def test_setup_needs_only_three_fields(setup):
    async def scenario(address):
        async with dial(address) as caller:
            await caller.send(setup)
            assert "".join(await caller.reply()) == GREETING

    run(scenario, create_app(EchoAgent))


def test_prompt_is_echoed_in_pieces():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt("not finished", last=False))
            await caller.send(prompt("I need a plumber"))
            pieces = await caller.reply()
            assert len(pieces) > 1
            assert "".join(pieces) == "You said: I need a plumber"

            await caller.send(prompt("Long reply!"))
            assert "".join(await caller.reply()) == LONG_REPLY

    run(scenario, create_app(EchoAgent))


def test_interrupt_stops_the_reply():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt("pause"))
            assert await caller.receive() == {"type": "text", "token": "one ", "last": False}
            await caller.send(INTERRUPT)
            await agent.stopped.wait()  # only cancelling gets here: the test has not released it
            agent.release.set()
            await caller.send(prompt("next"))
            assert await caller.reply() == ["Answer: ", "next"]
            [session] = app.state.sessions
            assert [i.model_dump() for i in session.interrupts] == [INTERRUPT]

    agent = PausingAgent()
    app = create_app(lambda: agent)
    run(scenario, app)


def test_interrupt_after_sending_finished_is_stored():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt("I need a plumber"))
            await caller.reply()
            await caller.send(INTERRUPT)
            await caller.send(prompt("next"))
            assert "".join(await caller.reply()) == "You said: next"
            [session] = app.state.sessions
            assert [i.model_dump() for i in session.interrupts] == [INTERRUPT]

    app = create_app(EchoAgent)
    run(scenario, app)


def test_new_prompt_replaces_the_reply():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt("pause"))
            assert (await caller.receive())["token"] == "one "
            await caller.send(prompt("next"))
            await agent.stopped.wait()
            agent.release.set()
            assert await caller.reply() == ["Answer: ", "next"]

    agent = PausingAgent()
    run(scenario, create_app(lambda: agent))


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "",
        "[1, 2]",
        b"\xff\x00",
        {"type": "mystery"},
        {"voicePrompt": "no type"},
        {"type": "setup", "sessionId": "VX1"},
        {"type": "setup", "callSid": "CA1"},
        {"type": "prompt", "lang": "en-US", "last": True},
        {"type": "interrupt", "utteranceUntilInterrupt": "no duration"},
    ],
    ids=str,
)
def test_bad_message_leaves_the_call_usable(bad, caplog):
    async def scenario(address):
        async with dial(address) as caller:
            await caller.send(bad)
            assert "".join(await caller.start()) == GREETING
            await caller.send(bad)
            await caller.send(prompt("hi"))
            assert "".join(await caller.reply()) == "You said: hi"

    run(scenario, create_app(EchoAgent))
    assert caplog.text.count("Ignored a bad message") == 2


def test_prompt_before_setup_leaves_the_call_usable(caplog):
    async def scenario(address):
        async with dial(address) as caller:
            await caller.send(prompt("too early"))
            assert "".join(await caller.start()) == GREETING

    run(scenario, create_app(EchoAgent))
    assert "Ignored a prompt before setup" in caplog.text


def test_reported_error_is_logged(caplog):
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send({"type": "error", "description": "the page is unhappy"})
            await caller.send(prompt("hi"))
            assert "".join(await caller.reply()) == "You said: hi"

    run(scenario, create_app(EchoAgent))
    assert "the page is unhappy" in caplog.text


def test_goodbye_ends_the_call():
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt("Goodbye!"))
            assert "".join(await caller.reply()) == "Goodbye."
            assert await caller.receive() == {"type": "end"}

    run(scenario, create_app(EchoAgent))


def test_hanging_up_cleans_up(caplog):
    async def scenario(address):
        async with dial(address) as caller:
            await caller.start()
            await caller.send(prompt("pause"))
            assert (await caller.receive())["token"] == "one "
            assert len(app.state.sessions) == 1
        await agent.stopped.wait()
        while app.state.sessions:
            await asyncio.sleep(0)
        assert "legwork-speaking" not in [task.get_name() for task in asyncio.all_tasks()]

    agent = PausingAgent()
    app = create_app(lambda: agent)
    run(scenario, app)
    assert not [r for r in caplog.records if r.exc_info or r.levelno >= logging.ERROR]


def test_two_calls_do_not_mix():
    async def scenario(address):
        async with dial(address) as first, dial(address) as second:
            await first.start()
            await second.start()
            await first.send(prompt("pause"))
            assert (await first.receive())["token"] == "one "

            await second.send(prompt("for the second caller"))
            assert await second.reply() == ["Answer: ", "for the second caller"]
            await second.send(INTERRUPT)
            await second.send(prompt("again"))
            assert await second.reply() == ["Answer: ", "again"]

            agents[0].release.set()
            assert await first.reply() == ["two ", "three ", "four"]
            assert sorted(len(s.interrupts) for s in app.state.sessions) == [0, 1]

    agents = []

    def make_agent():
        agents.append(PausingAgent())
        return agents[-1]

    app = create_app(make_agent)
    run(scenario, app)
