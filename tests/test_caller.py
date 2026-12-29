"""The rules that choose each line, without a connection."""

import asyncio
import logging

import pytest
from fakes import NOW, Clock, FakeFanOut, FakeUnderstanding, Talk, at, reading, run_fast, timing
from test_news import leg

from legwork.agent import FLUSH
from legwork.caller import APOLOGY, CONFIRMED, GOODBYE, HOLDING, CallerAgent, Question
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
    talk.legs.legs = (leg("Plumber A"),)
    assert talk.say("What happens now?") == "I'm still talking to Plumber A."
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


def confirmed_talk(*steps, clock=None, first=None):
    talk = Talk(first or complete(), *steps, clock=clock)
    talk.say(FIRST)
    assert talk.say("Yes.") == CONFIRMED
    talk.legs.legs = (leg("Plumber A"),)
    return talk


NEWS = "I'm still talking to Plumber A."


def test_the_yes_starts_the_legs_with_only_the_problem_and_the_time():
    talk = Talk(complete())
    talk.say(FIRST)
    assert talk.legs.started == []
    talk.say("Yes.")
    assert talk.legs.started == [("a leaking kitchen tap", talk.agent.confirmed.when)]


@pytest.mark.parametrize("text", ["Any news?", "any update", "Any updates?", "What's happening?", "What’s happening"])
def test_asking_for_news_never_asks_the_model(text):
    talk = confirmed_talk()
    assert talk.say(text) == NEWS
    assert talk.say(text) == NEWS
    assert len(talk.model.calls) == 1 and len(talk.legs.started) == 1


def test_news_before_a_confirmed_brief_goes_to_the_model():
    talk = Talk(complete(), complete())
    talk.say(FIRST)
    assert talk.say("Any news?") == READ_TOMORROW
    assert len(talk.model.calls) == 2


@pytest.mark.parametrize("failures", [0, 2])
def test_news_after_an_unanswered_turn_goes_to_the_model(failures):
    talk = confirmed_talk(*[OSError()] * failures, complete(FRIDAY, "yes"))
    if failures:
        assert talk.say("Make it Friday.") == HOLDING + APOLOGY
        assert talk.say("Any news?") == READ_FRIDAY
    else:
        assert talk.say("Make it Friday.", "Any news?") == READ_FRIDAY


def test_a_changed_brief_restarts_the_legs_only_after_the_yes():
    talk = confirmed_talk(complete(FRIDAY, "yes"))
    assert talk.say("Make it Friday.") == READ_FRIDAY
    assert len(talk.legs.started) == 1
    assert talk.say("Yes.") == CONFIRMED
    assert [when.day.day for _, when in talk.legs.started] == [31, 1]


def test_a_yes_to_the_same_brief_leaves_the_legs_running():
    talk = confirmed_talk(complete(FRIDAY, "yes"), complete(answer="no"))
    talk.say("Make it Friday.")
    assert talk.say("No, tomorrow morning as before.") == READ_TOMORROW
    assert talk.say("Yes.") == NEWS
    assert talk.agent.confirmed and len(talk.legs.started) == 1


def test_a_misread_turn_does_not_restart_the_legs():
    talk = confirmed_talk(reading("unclear"), complete())
    assert talk.say("Hmm.") == first(Question.DAY)  # the problem read back is kept
    assert talk.say("Never mind.") == READ_TOMORROW
    assert talk.say("Yes.") == NEWS
    assert len(talk.legs.started) == 1


def test_after_locking_the_other_rules_stay():
    talk = confirmed_talk(reading("other"), complete(answer="no"))
    assert talk.say("I need an electrician.") == first(Question.NOT_PLUMBING)
    assert talk.say("No.") == first(Question.CHANGE)
    assert talk.say("Any news?") == NEWS
    assert talk.say("Goodbye") == GOODBYE + "<hang up>"


def test_news_still_comes_when_the_time_asked_for_has_passed():
    today = complete(timing("today", "tomorrow", part="morning"))
    talk = confirmed_talk(today, clock=Clock(at(30, 11)), first=today)
    talk.clock.now = at(30, 13)
    assert talk.say("So what did they say?") == NEWS
    assert talk.say("Any news?") == NEWS


def test_a_burst_pipe_is_still_a_new_brief():
    burst = reading(problem="a burst pipe", words="burst pipe", when=TOMORROW, answer="yes")
    talk = confirmed_talk(burst)
    assert talk.say("Actually, it's a burst pipe.") == f"You need a plumber tomorrow morning for a burst pipe. {SHALL_I}"
    assert talk.agent.confirmed is None and len(talk.legs.started) == 1
    assert talk.say("Yes.") == CONFIRMED
    assert [problem for problem, _ in talk.legs.started] == ["a leaking kitchen tap", "a burst pipe"]


def test_a_new_day_keeps_the_problem_that_was_read_back():
    reworded = reading(problem="a tap", words="kitchen tap", when=FRIDAY, answer="no")
    talk = Talk(complete(), reworded)
    talk.say(FIRST)
    assert talk.say("No, Friday.") == READ_FRIDAY


def test_the_first_attempt_gets_4_seconds_and_the_second_8():
    async def scenario():
        agent = CallerAgent(FakeUnderstanding(HANG, HANG), Clock(), FakeFanOut())
        clock = asyncio.get_running_loop().time
        return [(piece, clock()) async for piece in agent.reply(FIRST)]

    HANG = FakeUnderstanding.HANG
    pieces = run_fast(scenario())
    assert [piece for piece, _ in pieces] == [HOLDING, FLUSH, APOLOGY]
    assert [time for _, time in pieces] == pytest.approx([4, 4, 12])
