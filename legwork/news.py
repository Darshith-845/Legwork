"""What the caller hears about the legs. Facts come only from finished ones."""

from collections.abc import Sequence
from datetime import datetime

from .brief import spoken_time
from .legs import LegSnapshot, LegState


def news(legs: Sequence[LegSnapshot], now: datetime) -> str:
    """One sentence for each plumber, the finished ones first."""
    return " ".join(_sentence(leg, now) for leg in sorted(legs, key=lambda leg: leg.state is not LegState.DONE))


def _sentence(leg: LegSnapshot, now: datetime) -> str:
    match leg.state:
        case LegState.TALKING:
            return f"I'm still talking to {leg.name}."
        case LegState.ON_HOLD:
            return f"{leg.name} has me on hold."
        case LegState.FAILED:
            return f"I couldn't get an answer from {leg.name}."
        case LegState.DONE:
            return _result(leg, now)


def _result(leg: LegSnapshot, now: datetime) -> str:
    slot, price, extras = leg.facts.slot, leg.facts.price, leg.facts.extras
    unknown = [
        name
        for name, fact in (("the time", slot), ("the price", price), ("whether there are extra charges", extras))
        if fact is None
    ]

    cost = ""
    if price:
        cost = f"{price.value} rupees"
        if extras:
            cost += (
                f" plus {extras.value} rupees extra, {leg.facts.total} rupees in total"
                if extras.value
                else " with nothing extra"
            )
    elif extras and extras.value:
        unknown[unknown.index("the price")] = f"the price before {extras.value} rupees extra"

    if slot:
        sentence = f"{leg.name} can come {_moment(slot.value, now)}" + (f", for {cost}" if cost else "")
    else:
        sentence = f"{leg.name} charges {cost}"  # a finished leg has a time or a price

    caveats = []
    if leg.fits is False:
        caveats.append("that time is outside what you asked for")
    if unknown:
        caveats.append(f"I couldn't confirm {' or '.join(unknown)}")
    return sentence + (f", but {', and '.join(caveats)}" if caveats else "") + "."


def _moment(slot: datetime, now: datetime) -> str:
    at = f"at {spoken_time(slot.hour * 60 + slot.minute)}"
    ahead = (slot.date() - now.date()).days
    if ahead in (0, 1):
        return f"{('today', 'tomorrow')[ahead]} {at}"
    return f"on {slot:%A}, {slot:%B} {slot.day}, {at}"
