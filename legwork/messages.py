"""Conversation Relay WebSocket messages.

https://www.twilio.com/docs/voice/conversationrelay/websocket-messages

Fields we don't know are ignored, because Twilio adds some when options are switched on.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter


# From the caller's side (Conversation Relay or the browser harness) to the server.


class Setup(BaseModel):
    type: Literal["setup"]
    sessionId: str
    callSid: str
    # Twilio does not say which fields are always sent, so a call never depends on the rest.
    accountSid: str | None = None
    parentCallSid: str | None = None
    from_: str | None = Field(default=None, alias="from")
    to: str | None = None
    forwardedFrom: str | None = None
    callType: str | None = None
    callerName: str | None = None
    direction: str | None = None
    callStatus: str | None = None
    customParameters: dict[str, Any] | None = None


class Prompt(BaseModel):
    type: Literal["prompt"]
    voicePrompt: str
    lang: str
    last: bool


class Interrupt(BaseModel):
    type: Literal["interrupt"]
    utteranceUntilInterrupt: str
    durationUntilInterruptMs: int


class Error(BaseModel):
    type: Literal["error"]
    description: str


Incoming = Setup | Prompt | Interrupt | Error

_incoming = TypeAdapter(Annotated[Incoming, Field(discriminator="type")])


def parse_incoming(raw: str | bytes) -> Incoming:
    """Raises pydantic.ValidationError if raw is not a valid message."""
    return _incoming.validate_json(raw)


# From the server to the caller's side.


class Text(BaseModel):
    type: Literal["text"] = "text"
    token: str
    last: bool


class End(BaseModel):
    type: Literal["end"] = "end"
    handoffData: str | None = None
