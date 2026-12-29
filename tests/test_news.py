import pytest
from fakes import NOW, at, timing

from legwork.brief import Timing, resolve
from legwork.legs import LegFacts, LegSnapshot, LegState
from legwork.listening import Fact
from legwork.news import news

MORNING = resolve(Timing.model_validate(timing("tomorrow", "tomorrow", part="morning")), NOW, NOW)


def leg(name, state=LegState.TALKING, slot=None, price=None, extras=None):
    facts = [value if value is None else Fact(value, "words", 0) for value in (slot, price, extras)]
    return LegSnapshot(name, state, MORNING, LegFacts(*facts), ())


@pytest.mark.parametrize(
    "facts, line",
    [
        (
            (at(31, 10), 400, 350),
            "Plumber A can come tomorrow at 10 AM, for 400 rupees plus 350 rupees extra, 750 rupees in total.",
        ),
        ((at(31, 11, 30), 500, 0), "Plumber A can come tomorrow at 11:30 AM, for 500 rupees with nothing extra."),
        (
            (at(31, 15), 600, 0),
            "Plumber A can come tomorrow at 3 PM, for 600 rupees with nothing extra, "
            "but that time is outside what you asked for.",
        ),
        (
            (at(31, 10), 400, None),
            "Plumber A can come tomorrow at 10 AM, for 400 rupees, "
            "but I couldn't confirm whether there are extra charges.",
        ),
        (
            (at(30, 15), 400, None),
            "Plumber A can come today at 3 PM, for 400 rupees, but that time is outside what you asked for, "
            "and I couldn't confirm whether there are extra charges.",
        ),
        (
            (None, 400, 0),
            "Plumber A charges 400 rupees with nothing extra, but I couldn't confirm the time.",
        ),
        ((at(31, 10), None, 0), "Plumber A can come tomorrow at 10 AM, but I couldn't confirm the price."),
        (
            (at(31, 10), None, None),
            "Plumber A can come tomorrow at 10 AM, "
            "but I couldn't confirm the price or whether there are extra charges.",
        ),
        (
            (at(31, 10), None, 350),
            "Plumber A can come tomorrow at 10 AM, but I couldn't confirm the price before 350 rupees extra.",
        ),
        (
            (at(1, 10, month=1, year=2027), 400, 0),
            "Plumber A can come on Friday, January 1, at 10 AM, for 400 rupees with nothing extra, "
            "but that time is outside what you asked for.",
        ),
    ],
)
def test_a_finished_leg(facts, line):
    assert news([leg("Plumber A", LegState.DONE, *facts)], NOW) == line
    assert "." not in line[:-1]


def test_finished_legs_come_first_and_the_others_give_no_facts():
    facts = (at(31, 10), 400, 350)
    legs = [
        leg("Plumber A", LegState.TALKING, *facts),
        leg("Plumber B", LegState.ON_HOLD, *facts),
        leg("Plumber C", LegState.FAILED, *facts),
        leg("Plumber D", LegState.DONE, at(31, 9), 100, 0),
    ]
    assert news(legs, NOW) == (
        "Plumber D can come tomorrow at 9 AM, for 100 rupees with nothing extra. I'm still talking to Plumber A. "
        "Plumber B has me on hold. I couldn't get an answer from Plumber C."
    )
