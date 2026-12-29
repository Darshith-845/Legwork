"""The only four things a leg can do on a call to a plumber, and the fixed words for them."""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import assert_never

from .brief import When


class LegQuestion(Enum):
    OFFER = "offer"  # when they could come, and the price
    EXTRAS = "extras"  # anything to pay on top


@dataclass(frozen=True)
class Ask:
    question: LegQuestion
    problem: str
    when: When


@dataclass(frozen=True)
class Press:
    digit: int


@dataclass(frozen=True)
class Wait:
    pass


@dataclass(frozen=True)
class HangUp:
    pass


LegAction = Ask | Press | Wait | HangUp


def words(action: LegAction, now: datetime) -> str | None:
    """What the transcript shows for an action, or None if it makes no sound."""
    match action:
        case Ask(LegQuestion.OFFER, problem, when):
            return (
                "Hi, this is Legwork, an automated assistant asking for a customer. "
                f"They need a plumber {when.spoken(now)} for {problem}. "
                "When could you come, and what would it cost?"
            )
        case Ask():
            return "Is there anything to pay on top of that?"
        case Press(digit):
            return f"[pressed {digit}]"
        case Wait():
            return None
        case HangUp():
            return "Thank you. That's all I need for now. Goodbye."
        case _:
            assert_never(action)
