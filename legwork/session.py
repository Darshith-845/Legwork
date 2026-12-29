"""One phone call: its connection, the reply being spoken, and interruption."""

import asyncio
import logging
from contextlib import aclosing

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .agent import FLUSH, HANG_UP, Agent, Pieces
from .messages import End, Error, Interrupt, Prompt, Setup, Text, parse_incoming

log = logging.getLogger("uvicorn.error.legwork")  # a child of uvicorn's logger, so it reaches the console


class CallSession:
    def __init__(self, websocket: WebSocket, agent: Agent) -> None:
        self.setup: Setup | None = None
        self.interrupts: list[Interrupt] = []  # what the caller had heard, each time they cut in
        self._websocket = websocket
        self._agent = agent
        self._speaking: asyncio.Task[None] | None = None

    async def run(self) -> None:
        """Handle messages until the caller hangs up."""
        try:
            while True:
                event = await self._websocket.receive()
                if event["type"] == "websocket.disconnect":
                    return
                await self._handle(event.get("text") or event.get("bytes") or "")
        finally:
            try:
                await self.stop_speaking()
            finally:
                await self._agent.close()

    async def say(self, pieces: Pieces) -> None:
        """Start speaking, replacing anything still being sent. Returns without waiting for it to finish."""
        await self.stop_speaking()
        self._speaking = asyncio.create_task(self._send_pieces(pieces), name="legwork-speaking")

    async def stop_speaking(self) -> None:
        """Once this returns, nothing more is sent from the reply that was in progress."""
        if self._speaking is None:
            return
        self._speaking.cancel()
        await asyncio.gather(self._speaking, return_exceptions=True)
        self._speaking = None

    async def _handle(self, raw: str | bytes) -> None:
        try:
            message = parse_incoming(raw)
        except ValidationError as error:
            reasons = "; ".join(f"{'.'.join(map(str, e['loc']))} {e['msg']}".strip() for e in error.errors())
            log.warning("Ignored a bad message: %s", reasons)
            return

        if isinstance(message, Error):
            log.error("Error reported by the caller's side: %s", message.description)
        elif isinstance(message, Setup):
            if self.setup:
                log.warning("Ignored a second setup")
                return
            self.setup = message
            await self.say(self._agent.greet())
        elif self.setup is None:
            log.warning("Ignored a %s before setup", message.type)
        elif isinstance(message, Interrupt):
            # Usually nothing is being sent by now: sending finishes long before the speech does.
            await self.stop_speaking()
            self.interrupts.append(message)
        elif isinstance(message, Prompt) and message.last:
            await self.say(self._agent.reply(message.voicePrompt))

    async def _send_pieces(self, pieces: Pieces) -> None:
        held: str | None = None  # sent once we know whether it is the last piece
        hang_up = False
        try:
            async with aclosing(pieces):
                try:
                    async for piece in pieces:
                        if piece is HANG_UP:
                            hang_up = True
                            break
                        if held is not None:
                            await self._send(Text(token=held, last=False))
                        held = None if piece is FLUSH else piece
                except WebSocketDisconnect:
                    raise
                except Exception:
                    # Still finish the reply below, or the caller's side would wait for the rest.
                    log.exception("The agent failed during a reply")
            if held is not None:
                await self._send(Text(token=held, last=True))
            if hang_up:
                await self._send(End())
        except WebSocketDisconnect:
            pass  # the caller hung up; run() cleans up

    async def _send(self, message: Text | End) -> None:
        await self._websocket.send_text(message.model_dump_json(exclude_none=True))
