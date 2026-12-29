"""Talks to the caller: their brief, then news. The model only reads what was said; every line is a fixed template."""

import asyncio
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum

from pydantic import ValidationError

from .agent import FLUSH, GREETING, HANG_UP, Pieces
from .brief import Brief
from .legs import FanOut
from .news import news
from .understanding import Reading, Turn, Understanding, check, said_since

log = logging.getLogger("uvicorn.error.legwork")

MODEL_TIMEOUT = 4.0  # seconds, for the first attempt
RETRY_TIMEOUT = 8.0  # for the second

GOODBYE = "Goodbye."
HOLDING = "One moment. "  # the page speaks a sentence only once a space follows it
APOLOGY = "Sorry, I'm having trouble. Could you say that again?"
CONFIRMED = "I'm contacting three demo plumbers now. Ask me for news any time."


class Question(Enum):
    """The first wording, and the one used when the same question is needed twice in a row."""

    NOT_PLUMBING = (
        "Sorry, this demo only covers plumbing. Is there a plumbing problem I can help with?",
        "I can only help with plumbing. Do you have a problem such as a leaking tap or a blocked drain?",
    )
    NOTHING_YET = (
        "Tell me what needs a plumber, and when.",
        "What needs a plumber, and when? For example, a leaking tap, tomorrow morning.",
    )
    PROBLEM = (
        "What is the problem?",
        "What needs fixing? For example, a leaking tap or a blocked sink.",
    )
    DAY = (
        "Which day would you like the plumber?",
        "Which day suits you? For example, tomorrow morning.",
    )
    PASSED = (
        "That time has already passed. Which day would you like instead?",
        "That time has passed. Which day suits you instead? For example, tomorrow morning.",
    )
    CHANGE = (
        "What should I change?",
        "What should I change? For example, say Friday afternoon.",
    )


# Whole turns that answer a read-back without asking the model.
YES = {
    "yes", "yeah", "yep", "yup", "yes please", "yes go ahead", "yeah go ahead", "yes thats right", "yes thats correct",
    "sure", "ok", "okay", "go ahead", "please do", "correct", "thats right", "thats correct", "sounds good",
}  # fmt: skip
NO = {"no", "nope", "nah", "no thanks", "no thank you", "not yet", "thats wrong", "no thats wrong"}

# Whole turns that ask for news without asking the model, once a brief is confirmed.
NEWS = {
    "news", "any news", "any news yet", "is there any news", "do you have any news", "whats the news",
    "update", "any update", "any updates", "any update yet", "any updates yet", "whats the update",
    "whats happening", "what is happening", "whats happening now", "whats new", "hows it going", "how is it going",
}  # fmt: skip


def read_back(brief: Brief, now: datetime) -> str:
    return (
        f"You need a plumber {brief.when.spoken(now)} for {brief.problem}. "
        "Shall I contact three demo plumbers for you?"
    )


@dataclass(frozen=True)
class State:
    reading: Reading | None = None  # the latest one a line was based on
    question: Question | None = None  # what we asked last, if that was a question from the list
    read_back: Brief | None = None  # the last brief read back
    awaiting_answer: bool = False  # nothing else has been asked since that read-back
    confirmed: Brief | None = None


class CallerAgent:
    def __init__(
        self,
        understanding: Understanding,
        now: Callable[[], datetime],
        fan_out: FanOut,
        timeout: float = MODEL_TIMEOUT,
        retry_timeout: float = RETRY_TIMEOUT,
    ) -> None:
        self._understanding = understanding
        self._now = now
        self._fan_out = fan_out
        self._timeout = timeout
        self._retry_timeout = retry_timeout
        self._turns: list[Turn] = []
        self._read_back_turn: Turn | None = None
        self._state = State()
        self._contacted: Brief | None = None  # the brief the legs were started for

    @property
    def confirmed(self) -> Brief | None:
        """The brief the caller said yes to, unless they have changed it since."""
        return self._state.confirmed

    async def greet(self) -> Pieces:
        yield GREETING
        self._said(GREETING)

    def reply(self, text: str) -> Pieces:
        # Not a generator itself: a reply cancelled before it starts never runs, and its words would be lost.
        answers_read_back = bool(self._turns) and self._turns[-1] is self._read_back_turn
        # After an apology the turn before it is still unanswered, and it may have been a change.
        up_to_date = bool(self._turns) and self._turns[-1].speaker == "legwork" and self._turns[-1].text != APOLOGY
        self._turns.append(Turn("caller", text, self._now()))
        return self._reply(text, answers_read_back, up_to_date)

    async def close(self) -> None:
        await self._fan_out.stop()

    async def _reply(self, text: str, answers_read_back: bool, up_to_date: bool) -> Pieces:
        # Cancelling can only strike at an await. State changes after a line's yield, with no await before the next one.
        phrase = " ".join(re.sub(r"[^\w\s]", "", text).casefold().split())
        if phrase == "goodbye":
            yield GOODBYE
            yield HANG_UP
            return

        if self._state.confirmed and up_to_date and phrase in NEWS:
            line = news(self._fan_out.snapshot(), self._now())
            yield line
            self._said(line)
            self._state = replace(self._state, question=None)
            return

        if answers_read_back and phrase in YES | NO:
            reading = self._state.reading.model_copy(update={"answer": "yes" if phrase in YES else "no"})
        else:
            reading = await self._understand(self._timeout)
            if reading is None:
                yield HOLDING
                yield FLUSH
                reading = await self._understand(self._retry_timeout)
            if reading is None:
                yield APOLOGY
                self._said(APOLOGY)
                return

        line, state = self._next(reading)
        yield line
        self._said(line)
        if state.awaiting_answer:
            self._read_back_turn = self._turns[-1]
        self._state = state
        if state.confirmed and not self._already_contacted(state.confirmed):
            self._contacted = state.confirmed
            self._fan_out.start(state.confirmed.problem, state.confirmed.when)

    def _already_contacted(self, brief: Brief) -> bool:
        return self._contacted is not None and brief.same_as(self._contacted)

    def _said(self, line: str) -> None:
        self._turns.append(Turn("legwork", line, self._now()))

    async def _understand(self, timeout: float) -> Reading | None:
        """One attempt. None if it failed, whatever the reason."""
        started = time.monotonic()
        outcome = "cancelled"
        try:
            async with asyncio.timeout(timeout):
                reading = await self._understanding.understand(tuple(self._turns))
            outcome = "ok"
            return reading
        except TimeoutError:
            outcome = "timeout"
        except ValidationError:
            outcome = "invalid reply"
        except Exception as error:
            # Only the type and code: the message may repeat what the caller said.
            outcome = f"{type(error).__name__} {getattr(error, 'code', '')}".strip()
        finally:
            log.info("Understanding took %d ms: %s", (time.monotonic() - started) * 1000, outcome)
        return None

    def _next(self, reading: Reading) -> tuple[str, State]:
        """The line to say, and the state once it is said. The first rule that fits wins."""
        now = self._now()
        old = self._state
        facts = check(reading, self._turns, now)
        if old.read_back and not (facts.problem and said_since(facts.problem_words, self._turns, self._read_back_turn)):
            # The caller has said nothing new about the problem, so another phrase for it is only the model's.
            facts = replace(facts, problem=old.read_back.problem, problem_words=old.read_back.problem_words)

        def ask(question: Question, confirmed: Brief | None = None) -> tuple[str, State]:
            first, again = question.value
            state = State(reading, question, old.read_back, False, confirmed)
            return again if question is old.question else first, state

        if facts.topic == "other":
            return ask(Question.NOT_PLUMBING, old.confirmed)
        if facts.problem is None:
            return ask(Question.PROBLEM if facts.topic == "plumbing" else Question.NOTHING_YET)
        if facts.when is None:
            return ask(Question.DAY)
        brief = Brief(facts.problem, facts.problem_words, facts.when)
        unchanged = old.confirmed is not None and brief.same_as(old.confirmed)
        if facts.when.passed(now) and not unchanged:
            return ask(Question.PASSED)

        reading_back = read_back(brief, now), State(reading, None, brief, True, None)
        if old.read_back is None or not brief.same_as(old.read_back):
            return reading_back
        if facts.answer == "yes" and old.awaiting_answer:
            # The legs keep running after a yes to the brief they were started for, so "contacting now" would be untrue.
            line = news(self._fan_out.snapshot(), now) if self._already_contacted(old.read_back) else CONFIRMED
            return line, replace(old, reading=reading, awaiting_answer=False, confirmed=old.read_back)
        if facts.answer == "no":
            return ask(Question.CHANGE, old.confirmed)
        if old.confirmed:
            return news(self._fan_out.snapshot(), now), replace(old, reading=reading, question=None)
        return reading_back
