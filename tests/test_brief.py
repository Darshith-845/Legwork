import pytest
from fakes import NOW, at, timing

from legwork.brief import Brief, Timing, resolve


def when(now=NOW, said_at=None, **said):
    return resolve(Timing.model_validate(timing(**said)), said_at or now, now)


JAN = {"month": 1, "year": 2027}


@pytest.mark.parametrize(
    "said, start, end, spoken",
    [
        ({"day": "today"}, at(30, 8), at(30, 20), "today"),
        ({"day": "today", "part": "evening"}, at(30, 17), at(30, 20), "today in the evening"),
        ({"day": "tomorrow"}, at(31, 8), at(31, 20), "tomorrow"),
        ({"day": "tomorrow", "part": "morning"}, at(31, 8), at(31, 12), "tomorrow morning"),
        (
            {"day": "day_after_tomorrow", "part": "afternoon"},
            at(1, 12, **JAN),
            at(1, 17, **JAN),
            "on Friday, January 1, in the afternoon,",
        ),
        ({"day": "friday", "part": "morning"}, at(1, 8, **JAN), at(1, 12, **JAN), "on Friday, January 1, in the morning,"),
        ({"day": "wednesday"}, at(6, 8, **JAN), at(6, 20, **JAN), "on Wednesday, January 6,"),  # today is one
        ({"day": "date", "dom": 5}, at(5, 8, **JAN), at(5, 20, **JAN), "on Tuesday, January 5,"),
        ({"day": "date", "dom": 1, "month": 1}, at(1, 8, **JAN), at(1, 20, **JAN), "on Friday, January 1,"),
        ({"day": "date", "dom": 31, "month": 12}, at(31, 8), at(31, 20), "tomorrow"),
        ({"day": "tomorrow", "after": (3, 0, "unsaid")}, at(31, 15), at(31, 20), "tomorrow after 3 PM"),
        ({"day": "tomorrow", "after": (15, 30, "unsaid")}, at(31, 15, 30), at(31, 20), "tomorrow after 3:30 PM"),
        ({"day": "tomorrow", "before": (12, 0, "pm")}, at(31, 8), at(31, 12), "tomorrow before noon"),
        ({"day": "tomorrow", "before": (8, 0, "unsaid")}, at(31, 8), at(31, 20), "tomorrow before 8 PM"),
        (
            {"day": "friday", "after": (10, 0, "unsaid"), "before": (2, 0, "unsaid")},
            at(1, 10, **JAN),
            at(1, 14, **JAN),
            "on Friday, January 1, between 10 AM and 2 PM,",
        ),
        (
            {"day": "tomorrow", "part": "morning", "before": (11, 0, "unsaid")},
            at(31, 8),
            at(31, 11),
            "tomorrow morning before 11 AM",
        ),
        # The exact time wins over a part of the day it does not fit.
        ({"day": "tomorrow", "part": "morning", "after": (3, 0, "unsaid")}, at(31, 15), at(31, 20), "tomorrow after 3 PM"),
        # Outside working hours.
        ({"day": "tomorrow", "after": (9, 0, "pm")}, at(31, 21), at(1, 0, **JAN), "tomorrow after 9 PM"),
        ({"day": "tomorrow", "before": (7, 0, "am")}, at(31, 0), at(31, 7), "tomorrow before 7 AM"),
        ({"day": "as_soon_as_possible"}, NOW, at(30, 20), "as soon as possible"),
        ({"day": "as_soon_as_possible", "part": "morning"}, at(30, 8), at(30, 12), "today in the morning"),
    ],
)
def test_days_and_times(said, start, end, spoken):
    found = when(**said)
    assert (found.start, found.end, found.spoken(NOW)) == (start, end, spoken)
    assert found.start.utcoffset() == NOW.utcoffset()
    assert not found.passed(NOW)


@pytest.mark.parametrize(
    "now, start, end",
    [
        (at(30, 19, 59), at(30, 19, 59), at(30, 20)),
        (at(30, 20), at(31, 8), at(31, 20)),
        (at(30, 22), at(31, 8), at(31, 20)),
        (at(31, 22), at(1, 8, **JAN), at(1, 20, **JAN)),
    ],
)
def test_as_soon_as_possible_around_closing_time(now, start, end):
    found = when(now, day="as_soon_as_possible")
    assert (found.start, found.end, found.spoken(now)) == (start, end, "as soon as possible")


@pytest.mark.parametrize(
    "now, said",
    [
        (at(30, 12), {"day": "today", "part": "morning"}),
        (at(30, 20), {"day": "today"}),
        (NOW, {"day": "date", "dom": 29, "month": 12}),
        (at(2, 10, **JAN), {"day": "date", "dom": 30, "month": 12}),
        (NOW, {"day": "date", "dom": 1, "month": 1, "year": 2026}),
    ],
)
def test_already_past(now, said):
    assert when(now, **said).passed(now)


def test_a_window_under_way_has_not_passed():
    assert not when(at(30, 11, 59), day="today", part="morning").passed(at(30, 11, 59))


@pytest.mark.parametrize(
    "said",
    [
        {},
        {"day": "none", "part": "morning"},
        {"day": "date"},
        {"day": "date", "dom": 30, "month": 2},
        {"day": "tomorrow", "after": (5, 0, "pm"), "before": (3, 0, "pm")},
    ],
)
def test_no_usable_day(said):
    assert when(**said) is None


def test_days_count_from_when_they_were_said():
    found = when(now=at(31, 0, 5), said_at=at(30, 23, 58), day="tomorrow")
    assert (found.start, found.spoken(at(31, 0, 5))) == (at(31, 8), "today")


def test_the_same_brief_ignores_the_moving_clock_and_the_article():
    first = Brief("a leaking tap", "tap leaks", when(day="as_soon_as_possible"))
    later = Brief("Leaking tap", "leaks", when(at(30, 10, 1), day="as_soon_as_possible"))
    assert first.same_as(later)
    assert not first.same_as(Brief("a blocked sink", "tap leaks", first.when))
    assert not first.same_as(Brief("a leaking tap", "tap leaks", when(day="today")))
