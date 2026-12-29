"""The rules that choose each line, without a connection."""

import asyncio
import logging

import pytest
from fakes import NOW, Clock, FakeUnderstanding, Talk, at, reading, timing

from legwork.caller import ALREADY_CONFIRMED, APOLOGY, CONFIRMED, GOODBYE, HOLDING, Question
from legwork.understanding import parse

TAP = {"problem": "a leaking kitchen tap", "words": "kitchen tap is leaking"}
TOMORROW = timing("tomorrow", "tomorrow", part="morning")
FRIDAY = timing("friday", "friday", part="morning")

FIRST = "I need a plumber tomorrow morning, my kitchen tap is leaking."
SHALL_I = "Shall I contact three demo plumbers for you?"
READ_TOMORROW = f"You need a plumber tomorrow morning for a leaking kitchen tap. {SHALL_I}"
READ_FRIDAY = f"You need a plumber on Friday, January 1, in the morning, for a leaking kitchen tap. {SHALL_I}"


def complete(when=TOMORROW, answer="none"):
    return reading(**TAP, when=when, answer=answer)


def first(question):
    return question.value[0]


def again(question):
    return question.value[1]


def test_a_complete_sentence_is_read_back_and_yes_locks_it():
    talk = Talk(complete())
    assert talk.say(FIRST) == READ_TOMORROW
    assert talk.agent.confirmed is None
    assert talk.say("Yes.") == CONFIRMED
    brief = talk.agent.confirmed
    assert (brief.problem, brief.problem_words) == ("a leaking kitchen tap", "kitchen tap is leaking")
    assert (brief.when.start, brief.when.end) == (at(31, 8), at(31, 12))
    assert len(talk.model.calls) == 1


def test_the_example_call():
    talk = Talk(reading(**TAP), complete(), complete(FRIDAY, "no"))
    assert talk.say("I need a plumber, my kitchen tap is leaking.") == "Which day would you like the plumber?"
    assert talk.say("Tomorrow morning.") == READ_TOMORROW
    assert talk.say("No, Friday.") == READ_FRIDAY
    assert talk.say("Yes.") == CONFIRMED
    assert talk.agent.confirmed.when.start == at(1, 8, month=1, year=2027)
    assert [turn.speaker for turn in talk.model.calls[-1]] == ["caller", "legwork"] * 2 + ["caller"]


@pytest.mark.parametrize(
    "found, question",
    [
        (reading("unclear"), Question.NOTHING_YET),
        (reading(), Question.PROBLEM),
        (reading(when=TOMORROW), Question.PROBLEM),
        (reading(**TAP), Question.DAY),
        (reading(**TAP, when=timing("today", "tomorrow", part="morning")), Question.PASSED),
        (reading("other"), Question.NOT_PLUMBING),
    ],
)
def test_one_question_at_a_time_and_another_wording_the_second_time(found, question):
    talk = Talk(found, found, clock=Clock(at(30, 13)))
    assert talk.say(FIRST) == first(question)
    assert talk.say("Hmm.") == again(question)


@pytest.mark.parametrize("text, answer", [("No, Friday.", "no"), ("Yes, but make it Friday.", "yes")])
def test_a_change_is_read_back_and_not_locked(text, answer):
    talk = Talk(complete(), complete(FRIDAY, answer))
    talk.say(FIRST)
    assert talk.say(text) == READ_FRIDAY
    assert talk.agent.confirmed is None


def test_a_plain_no_asks_what_to_change():
    talk = Talk(complete(), complete(answer="no"), complete(answer="yes"))
    talk.say(FIRST)
    assert talk.say("No!") == first(Question.CHANGE)
    assert len(talk.model.calls) == 1
    assert talk.say("No.") == again(Question.CHANGE)
    assert talk.say("Nothing, it is fine.") == READ_TOMORROW  # we had asked something else since
    assert talk.agent.confirmed is None
    assert talk.say("ok") == CONFIRMED


def test_yes_in_other_words_asks_the_model_and_locks():
    talk = Talk(complete(), complete(answer="yes"))
    talk.say(FIRST)
    assert talk.say("Yes, that would be lovely.") == CONFIRMED
    assert len(talk.model.calls) == 2


def test_yes_before_a_read_back_locks_nothing():
    talk = Talk(reading("unclear", answer="yes"), complete(answer="yes"))
    assert talk.say("Yes.") == first(Question.NOTHING_YET)
    assert talk.say(FIRST) == READ_TOMORROW
    assert talk.agent.confirmed is None


def test_yes_does_not_lock_the_old_brief_if_a_change_came_in_between():
    talk = Talk(complete(), complete(FRIDAY, "yes"))
    talk.say(FIRST)
    assert talk.say("No, Friday.", "Yes.") == READ_FRIDAY
    assert talk.agent.confirmed is None


def test_yes_after_a_failed_change_goes_to_the_model():
    talk = Talk(complete(), OSError(), OSError(), complete(FRIDAY, "yes"))
    talk.say(FIRST)
    assert talk.say("No, Friday.") == HOLDING + APOLOGY
    assert talk.say("Yes.") == READ_FRIDAY


def test_yes_too_late_does_not_lock_a_time_that_has_passed():
    talk = Talk(complete(timing("today", "tomorrow", part="morning")), clock=Clock(at(30, 11, 59)))
    talk.say(FIRST)
    talk.clock.now = at(30, 12)
    assert talk.say("Yes.") == first(Question.PASSED)
    assert talk.agent.confirmed is None


def test_as_soon_as_possible_can_be_confirmed_a_minute_later():
    asap = timing("as_soon_as_possible", "right now")
    talk = Talk(complete(asap), complete(asap, "yes"))
    line = talk.say("My kitchen tap is leaking, send someone right now")
    assert line == f"You need a plumber as soon as possible for a leaking kitchen tap. {SHALL_I}"
    talk.clock.now = at(30, 10, 1)
    assert talk.say("Yes, that is what I want") == CONFIRMED
    assert talk.agent.confirmed.when.start == NOW


def test_after_locking():
    talk = Talk(complete(), complete(answer="yes"), complete(FRIDAY, "yes"))
    talk.say(FIRST)
    talk.say("Yes.")
    assert talk.say("What happens now?") == ALREADY_CONFIRMED
    assert talk.agent.confirmed
    assert talk.say("Make it Friday.") == READ_FRIDAY
    assert talk.agent.confirmed is None
    assert talk.say("Sure!") == CONFIRMED
    assert talk.agent.confirmed.when.day.day == 1


def test_not_plumbing_and_then_plumbing():
    talk = Talk(reading("other"), complete())
    assert talk.say("I need an electrician.") == first(Question.NOT_PLUMBING)
    assert talk.say(FIRST) == READ_TOMORROW


@pytest.mark.parametrize("problem, words", [("a burst pipe", "burst pipe"), ("a tap, 90000 00000", TAP["words"])])
def test_a_dropped_problem_counts_as_missing(problem, words):
    talk = Talk(reading(problem=problem, words=words, when=TOMORROW))
    assert talk.say(FIRST) == first(Question.PROBLEM)


def test_a_dropped_day_counts_as_missing():
    assert Talk(complete(timing("friday", "friday"))).say(FIRST) == first(Question.DAY)


def test_goodbye_never_asks_the_model():
    talk = Talk()
    assert talk.say("GOODBYE!") == GOODBYE + "<hang up>"
    assert talk.model.calls == []


def invalid_reply():
    try:
        parse('{"topic": "my secret words"}')
    except ValueError as error:
        return error


class RateLimited(Exception):
    code = 429


@pytest.mark.parametrize(
    "failure, outcome",
    [
        (FakeUnderstanding.HANG, "timeout"),
        (RateLimited("my secret words"), "RateLimited 429"),
        (invalid_reply(), "invalid reply"),
    ],
    ids=["timeout", "API error", "invalid reply"],
)
def test_two_failures_apologise_and_the_next_turn_works(failure, outcome, caplog):
    caplog.set_level(logging.INFO)
    talk = Talk(failure, failure, complete(), timeout=0.01)
    assert talk.say("My kitchen tap is leaking.") == HOLDING + APOLOGY
    assert len(talk.model.calls) == 2
    assert talk.say("Tomorrow morning.") == READ_TOMORROW
    assert "My kitchen tap is leaking." in [turn.text for turn in talk.model.calls[-1]]

    logged = [r.getMessage() for r in caplog.records if "Understanding took" in r.getMessage()]
    assert [line.split(": ")[1] for line in logged] == [outcome, outcome, "ok"]
    assert all(" ms" in line for line in logged)
    assert "secret" not in caplog.text and "kitchen" not in caplog.text


def test_cancelling_during_the_model_call_changes_nothing_but_the_transcript():
    async def scenario():
        reply = asyncio.create_task(anext(talk.agent.reply("No, Friday.")))
        await talk.model.started.wait()
        before = talk.agent._state
        reply.cancel()
        await asyncio.gather(reply, return_exceptions=True)
        assert talk.model.cancelled.is_set() and talk.agent._state is before
        return [piece async for piece in talk.agent.reply("Yes.")]

    talk = Talk(complete(), FakeUnderstanding.HANG, complete(FRIDAY, "yes"))
    talk.say(FIRST)
    assert asyncio.run(scenario()) == [READ_FRIDAY]
