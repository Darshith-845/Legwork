from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .agent import Agent, EchoAgent
from .session import CallSession

STATIC = Path(__file__).parent / "static"


def create_app(make_agent: Callable[[], Agent] = EchoAgent) -> FastAPI:
    """make_agent is called once per call, so an agent may keep state about its caller."""
    app = FastAPI(title="Legwork")
    app.state.sessions = set()
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.websocket("/ws")
    async def call(websocket: WebSocket) -> None:
        await websocket.accept()
        session = CallSession(websocket, make_agent())
        app.state.sessions.add(session)
        try:
            await session.run()
        finally:
            app.state.sessions.discard(session)

    return app


app = create_app()
