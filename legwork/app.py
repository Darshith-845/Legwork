import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from .agent import Agent
from .caller import CallerAgent
from .legs import FanOut
from .listening import GeminiListening, Limiter
from .session import CallSession
from .understanding import DEFAULT_MODEL, GeminiUnderstanding, gemini_client

STATIC = Path(__file__).parent / "static"


class SettingsError(Exception):
    """Its message is shown to whoever starts the server."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    timezone: ZoneInfo


def read_settings() -> Settings:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SettingsError("GEMINI_API_KEY is not set. See \"Running it\" in the README.")
    name = os.environ.get("LEGWORK_TIMEZONE") or "Asia/Kolkata"
    try:
        timezone = ZoneInfo(name)
    except (OSError, ValueError, KeyError):  # ZoneInfoNotFoundError is a KeyError
        raise SettingsError(f"LEGWORK_TIMEZONE is not a known time zone: {name}") from None
    return Settings(api_key, os.environ.get("LEGWORK_MODEL") or DEFAULT_MODEL, timezone)


class CheckSettings:
    """Refuses to start with one line. An exception from the lifespan would print a traceback."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            try:
                read_settings()
            except SettingsError as error:
                await receive()
                await send({"type": "lifespan.startup.failed", "message": str(error)})
                return
        await self._app(scope, receive, send)


@asynccontextmanager
async def _gemini_agents(app: FastAPI) -> AsyncIterator[None]:
    settings = read_settings()
    client = gemini_client(settings.api_key)
    understanding = GeminiUnderstanding(client, settings.model)
    listening = GeminiListening(client, settings.model)
    limiter = Limiter()  # one for the whole server

    def now() -> datetime:
        return datetime.now(settings.timezone)

    app.state.make_agent = lambda: CallerAgent(understanding, now, FanOut(listening, limiter, now))
    try:
        yield
    finally:
        await client.aio.aclose()
        client.close()


def create_app(make_agent: Callable[[], Agent] | None = None) -> FastAPI:
    """make_agent is called once per call, so an agent may keep state about its caller.

    Without it, callers talk to CallerAgent, and the settings are read when the server starts.
    """
    app = FastAPI(title="Legwork", lifespan=None if make_agent else _gemini_agents)
    if make_agent is None:
        app.add_middleware(CheckSettings)
    app.state.make_agent = make_agent
    app.state.sessions = set()
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.websocket("/ws")
    async def call(websocket: WebSocket) -> None:
        await websocket.accept()
        session = CallSession(websocket, app.state.make_agent())
        app.state.sessions.add(session)
        try:
            await session.run()
        finally:
            app.state.sessions.discard(session)

    return app


app = create_app()
