"""The caller's brief, and working out real times from what they said. No I/O: the clock is always an argument."""

import calendar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

Day = Literal[
    "today",
    "tomorrow",
    "day_after_tomorrow",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "date",
    "as_soon_as_possible",
    "none",
]
Part = Literal["morning", "afternoon", "evening", "none"]

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

# Times of day are minutes since midnight, because a window may end at 24:00.
NOON = 12 * 60
MIDNIGHT = 24 * 60
WINDOWS = {
    "morning": (8 * 60, NOON),
    "afternoon": (NOON, 17 * 60),
    "evening": (17 * 60, 20 * 60),
    "none": (8 * 60, 20 * 60),
}
WHOLE_DAY = WINDOWS["none"]


class ClockTime(BaseModel):
    """A time as the caller said it."""

    hour: int = Field(ge=0, le=23)
    minute: int = Field(ge=0, le=59)
    half: Literal["am", "pm", "unsaid"] = Field(description="unsaid unless the caller said AM or PM")


class Timing(BaseModel):
    """When the caller wants a plumber, as they said it. Code works out the actual date."""

    day: Day
    day_words: str | None = Field(description="The caller's exact words for the day")
    day_of_month: int | None = Field(ge=1, le=31, description="Only when day is date")
    month: int | None = Field(ge=1, le=12, description="Only when day is date and a month was said")
    year: int | None = Field(ge=2000, le=2100, description="Only when day is date and a year was said")
    part: Part
    after: ClockTime | None = Field(description="Not before this time")
    before: ClockTime | None = Field(description="Not after this time")


@dataclass(frozen=True)
class When:
    """Equality ignores start and end: "as soon as possible" starts now, so its start moves with the clock."""

    day: date
    asap: bool
    part: Part
    after: int | None
    before: int | None
    start: datetime = field(compare=False)
    end: datetime = field(compare=False)

    def passed(self, now: datetime) -> bool:
        return self.end <= now

    def spoken(self, now: datetime) -> str:
        """Reads naturally between "You need a plumber" and "for a leaking tap"."""
        if self.asap:
            return "as soon as possible"
        details = []
        if self.after is not None and self.before is not None:
            details.append(f"between {spoken_time(self.after)} and {spoken_time(self.before)}")
        elif self.after is not None:
            details.append(f"after {spoken_time(self.after)}")
        elif self.before is not None:
            details.append(f"before {spoken_time(self.before)}")

        ahead = (self.day - now.date()).days
        if ahead == 1:
            return " ".join([f"tomorrow {self.part}" if self.part != "none" else "tomorrow", *details])
        if self.part != "none":
            details.insert(0, f"in the {self.part}")
        if ahead == 0:
            return " ".join(["today", *details])
        named = f"on {self.day:%A}, {self.day:%B} {self.day.day}"
        if ahead > 300:
            named += f", {self.day.year}"
        return ", ".join([named, *details]) + ","


@dataclass(frozen=True)
class Brief:
    problem: str  # a short phrase, such as "a leaking kitchen tap"
    problem_words: str  # what the caller said, which the phrase came from
    when: When

    def same_as(self, other: "Brief") -> bool:
        """Whether a caller who confirmed one has confirmed the other."""
        return _plain_phrase(self.problem) == _plain_phrase(other.problem) and self.when == other.when


def _plain_phrase(phrase: str) -> str:
    words = phrase.casefold().split()
    return " ".join(words[1:] if words[:1] in (["a"], ["an"], ["the"]) else words)


def spoken_time(minutes: int) -> str:
    # No full stops, because the page would end a sentence there.
    if minutes == NOON:
        return "noon"
    if minutes in (0, MIDNIGHT):
        return "midnight"
    hour, minute = divmod(minutes, 60)
    clock = f"{(hour - 1) % 12 + 1}" + (f":{minute:02}" if minute else "")
    return f"{clock} {'AM' if hour < 12 else 'PM'}"


def resolve(timing: Timing, said_at: datetime, now: datetime) -> When | None:
    """None if there is no usable day. The result may have passed already: see When.passed.

    Days such as "tomorrow" count from said_at, so they don't move if the call runs past midnight.
    """
    limits = _limits(timing)
    if limits is None:
        return None
    part, after, before = limits

    if timing.day == "as_soon_as_possible":
        today = now.date()
        if (part, after, before) != ("none", None, None):
            when = _window(today, part, after, before, now)
            return _window(today + timedelta(days=1), part, after, before, now) if when.passed(now) else when
        whole = _window(today, "none", None, None, now)
        if whole.passed(now):
            whole = _window(today + timedelta(days=1), "none", None, None, now)
            return When(whole.day, True, "none", None, None, whole.start, whole.end)
        return When(today, True, "none", None, None, now, whole.end)

    day = _date(timing, said_at.date())
    return _window(day, part, after, before, now) if day else None


def slot_time(day: Day, clock: ClockTime, said_at: datetime, asked: When) -> datetime | None:
    """When a plumber can come. No day said means the day the caller asked for. None if the day is unusable."""
    if day == "none" or day == WEEKDAYS[asked.day.weekday()]:
        on = asked.day
    elif day in ("date", "as_soon_as_possible"):  # shortcut: no day of the month. Add it if a plumber gives one.
        return None
    else:
        on = said_at.date() + _days_ahead(day, said_at.date())
    midnight = datetime(on.year, on.month, on.day, tzinfo=said_at.tzinfo)
    return midnight + timedelta(minutes=_settle(clock, "none", is_end=False))


def _date(timing: Timing, said_on: date) -> date | None:
    if timing.day == "none":
        return None
    if timing.day == "date":
        return _explicit_date(timing, said_on)
    return said_on + _days_ahead(timing.day, said_on)


def _days_ahead(day: Day, said_on: date) -> timedelta:
    if day in WEEKDAYS:
        return timedelta(days=(WEEKDAYS.index(day) - said_on.weekday()) % 7 or 7)
    return timedelta(days={"today": 0, "tomorrow": 1, "day_after_tomorrow": 2}[day])


def _explicit_date(timing: Timing, said_on: date) -> date | None:
    """The date meant, filling in a month or year that was not said."""
    if timing.day_of_month is None:
        return None
    if timing.month is None:  # "the 5th": the next one
        earliest = said_on
        months = [divmod(said_on.year * 12 + said_on.month - 1 + ahead, 12) for ahead in range(13)]
        options = [(year, month + 1) for year, month in months]
    else:
        # A date in the past month was probably meant as said, so it should count as passed, not as next year.
        earliest = said_on - timedelta(days=30)
        years = [timing.year] if timing.year else range(said_on.year - 1, said_on.year + 9)
        options = [(year, timing.month) for year in years]
    for year, month in options:
        if timing.day_of_month <= calendar.monthrange(year, month)[1]:
            found = date(year, month, timing.day_of_month)
            if timing.year or found >= earliest:
                return found
    return None


def _limits(timing: Timing) -> tuple[Part, int | None, int | None] | None:
    """The part of the day and the time limits, or None if they contradict each other."""
    after = _settle(timing.after, timing.part, is_end=False)
    before = _settle(timing.before, timing.part, is_end=True)
    if after is not None and before is not None and after >= before:
        return None
    part = timing.part
    if (after is not None and not _fits(after, part, False)) or (before is not None and not _fits(before, part, True)):
        part = "none"  # an exact time says more than "morning"
    return part, after, before


def _settle(said: ClockTime | None, part: Part, is_end: bool) -> int | None:
    if said is None:
        return None
    minutes = said.hour * 60 + said.minute
    if said.hour > 12 or (said.hour == 0 and said.half == "unsaid"):
        return minutes
    morning = said.hour % 12 * 60 + said.minute
    if said.half != "unsaid":
        return morning + (NOON if said.half == "pm" else 0)
    # "After 3" can only be 3 PM: take the reading that falls in the part of the day, or else in the working day.
    for window in (part, "none"):
        for option in (morning, morning + NOON):
            if _fits(option, window, is_end):
                return option
    return morning + NOON


def _fits(minutes: int, part: Part, is_end: bool) -> bool:
    start, end = WINDOWS[part]
    return start < minutes <= end if is_end else start <= minutes < end


def _window(day: date, part: Part, after: int | None, before: int | None, now: datetime) -> When:
    start, end = WINDOWS[part]
    # A limit outside working hours opens the other end too, or "after 9 PM" would leave nothing.
    if after is not None:
        end = end if after < end else MIDNIGHT
        start = after
    if before is not None:
        start = start if start < before else 0
        end = before
    midnight = datetime(day.year, day.month, day.day, tzinfo=now.tzinfo)
    return When(
        day, False, part, after, before, midnight + timedelta(minutes=start), midnight + timedelta(minutes=end)
    )
