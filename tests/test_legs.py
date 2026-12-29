"""Whole legs against the demo plumbers, on a clock that jumps."""

import asyncio
import json
import logging
from pathlib import Path

import pytest
from fakes import NOW, Clock, FakeListening, FakeUnderstanding, at, line_reading, reading, run_fast, timing

from legwork.actions import Ask, HangUp, LegQuestion, Press, Wait, words
from legwork.brief import Timing, resolve
from legwork.caller import CONFIRMED, CallerAgent
from legwork.legs import FanOut
from legwork.listening import Limiter, parse_line
from legwork.news import news
from legwork.plumbers import demo_plumbers
from scripts.check_legs import EXPECTED, actual

HANG = FakeListening.HANG
RIGHT = FakeListening.RIGHT
PROBLEM = "a leaking kitchen tap"
OFFER, EXTRAS = "offer", "extras"
SAVED = json.loads((Path(__file__).parent / "leg_replies.json").read_text())


def when(now=NOW, **said):
    return resolve(Timing.model_validate(timing(**said)), now, now)


TOMORROW = when(day="tomorrow", part="morning")


class Recorded:
    """Passes everything on to a plumber, and keeps the actions."""

    def __init__(self, plumber):
        self.plumber = plumber
        self.actions = []

    async def send(self, action):
        self.actions.append(action)
        await self.plumber.send(action)

    async def receive(self):
        return await self.plumber.receive()

    @property
    def short(self):
        return [a.question.value if isinstance(a, Ask) else a.digit if isinstance(a, Press) else a for a in self.actions]


class Scripted:
    """Says its lines in order, each some seconds after the one before was heard. Then it is silent."""

    def __init__(self, *lines):
        self.lines = list(lines)
        self.last_heard = 0

    async def send(self, action):
        pass

    async def receive(self):
        if not self.lines:
            await asyncio.sleep(10_000)
        delay, line = self.lines[0]
        clock = asyncio.get_running_loop().time
        await asyncio.sleep(self.last_heard + delay - clock())
        self.last_heard = clock()
        self.lines.pop(0)
        return line


class Run:
    """The legs of one call. Use it inside run_fast."""

    def __init__(self, model=None, limiter=None, only="ABC", now=lambda: NOW, **replaced):
        def plumbers(now):
            chosen = demo_plumbers(now) | {f"Plumber {letter}": plumber for letter, plumber in replaced.items()}
            self.plumbers = {name: Recorded(p) for name, p in chosen.items() if name[-1] in only}
            return self.plumbers

        self.model = model or FakeListening()
        self.fan_out = FanOut(self.model, limiter or Limiter(), now, plumbers)

    async def finish(self, asked=TOMORROW):
        self.fan_out.start(PROBLEM, asked)
        await asyncio.gather(*leg_tasks())
        return self

    def leg(self, letter):
        return next(leg for leg in self.fan_out.snapshot() if leg.name[-1] == letter)

    def states(self):
        return "".join(leg.state.name[0] for leg in self.fan_out.snapshot())  # T, O, D or F

    def actions(self, letter):
        return self.plumbers[f"Plumber {letter}"].short


def leg_tasks():
    return [task for task in asyncio.all_tasks() if task.get_name().startswith("legwork-leg")]


def finish(*args, asked=TOMORROW, **kwargs):
    async def scenario():
        return await Run(*args, **kwargs).finish(asked)

    return run_fast(scenario())


def values(leg):
    facts = leg.facts
    return tuple(fact and fact.value for fact in (facts.slot, facts.price, facts.extras))


# ---------- 1. Whole conversations ----------


def test_the_three_conversations():
    run = finish()
    assert run.states() == "DDD"
    assert run.actions("A") == [OFFER, EXTRAS, HangUp()]
    assert run.actions("B") == [2, OFFER, EXTRAS, HangUp()]
    assert run.actions("C") == [Wait(), OFFER, EXTRAS, HangUp()]
    assert values(run.leg("A")) == (at(31, 10), 400, 350)
    assert values(run.leg("B")) == (at(31, 15), 600, 0)
    assert values(run.leg("C")) == (at(31, 11, 30), 500, 0)
    assert [leg.facts.total for leg in run.fan_out.snapshot()] == [750, 600, 500]
    assert [leg.fits for leg in run.fan_out.snapshot()] == [True, False, True]
    assert len(run.model.calls) == 9


def test_the_transcript_and_where_each_fact_came_from():
    leg = finish(only="A").leg("A")
    assert [f"{line.speaker}: {line.text}" for line in leg.transcript] == [
        "plumber: Plumber A, how can I help?",
        "legwork: Hi, this is Legwork, an automated assistant asking for a customer. "
        "They need a plumber tomorrow morning for a leaking kitchen tap. When could you come, and what would it cost?",
        "plumber: I can come at 10 AM. The repair is 400 rupees.",
        "legwork: Is there anything to pay on top of that?",
        "plumber: Yes, there is a visit charge of 350 rupees.",
        "legwork: Thank you. That's all I need for now. Goodbye.",
    ]
    for fact, place in ((leg.facts.slot, 2), (leg.facts.price, 2), (leg.facts.extras, 4)):
        assert fact.line == place and fact.quote in leg.transcript[place].text


def test_a_mentions_the_visit_charge_only_when_asked():
    transcript = finish(only="A").leg("A").transcript
    [charge] = [i for i, line in enumerate(transcript) if "350" in line.text]
    assert transcript[charge - 1].text == words(Ask(LegQuestion.EXTRAS, PROBLEM, TOMORROW), NOW)


def test_nothing_extra_is_not_believed_before_we_ask():
    assumed = line_reading(
        slot=((10, 0, "am"), "10 AM"), price=(400, "400 rupees"), extras=(0, "The repair is 400 rupees")
    )
    run = finish(FakeListening(A=[RIGHT, assumed]), only="A")
    assert run.leg("A").facts.total == 750


def test_a_visit_charge_misread_as_the_price_does_not_replace_it():
    misread = line_reading(price=(350, "350 rupees"), extras=(350, "350 rupees"))
    run = finish(FakeListening(A=[RIGHT, RIGHT, misread]), only="A")
    assert values(run.leg("A")) == (at(31, 10), 400, 350)


def test_the_saved_replies_give_the_saved_result():
    """Written by hand or recorded by scripts/check_legs.py: see "source" in the file."""
    model = FakeListening()
    replies = {name: list(saved["replies"]) for name, saved in SAVED["legs"].items()}

    async def listen(lines):
        name = asyncio.current_task().get_name().removeprefix("legwork-leg ")
        return parse_line(replies[name].pop(0))

    model.listen = listen
    run = finish(model)
    found = {leg.name: actual(leg) == EXPECTED[leg.name] for leg in run.fan_out.snapshot()}
    assert found == {name: saved["passed"] for name, saved in SAVED["legs"].items()}


# ---------- 2 and 3. Side by side ----------


def test_the_legs_overlap():
    async def scenario():
        run = Run(FakeListening(A=[HANG], B=[HANG], C=[HANG]))
        run.fan_out.start(PROBLEM, TOMORROW)
        await asyncio.sleep(5)
        assert run.model.waiting == {"Plumber A", "Plumber B", "Plumber C"}
        assert run.states() == "TTT"
        run.model.release.set()
        await asyncio.gather(*leg_tasks())
        assert run.states() == "DDD"

    run_fast(scenario())


@pytest.mark.parametrize("letter", "ABC")
def test_an_unexpected_error_stays_in_its_leg(letter, caplog):
    class Broken(Scripted):
        async def receive(self):
            raise RuntimeError("the line is broken")

    run = finish(**{letter: Broken()})
    assert run.states() == "".join("F" if other == letter else "D" for other in "ABC")
    assert "unexpected error" in caplog.text


# ---------- 4. Holding ----------


def test_c_is_reported_as_on_hold_and_continues():
    async def scenario():
        run = Run(only="C")
        run.fan_out.start(PROBLEM, TOMORROW)
        await asyncio.sleep(1)
        assert run.states() == "T"
        await asyncio.sleep(5)
        assert run.states() == "O"
        assert news(run.fan_out.snapshot(), NOW) == "Plumber C has me on hold."
        await asyncio.sleep(17)
        assert run.states() == "T"
        await asyncio.gather(*leg_tasks())
        assert run.states() == "D"

    run_fast(scenario())


def test_an_answer_after_ten_silent_seconds_is_still_read():
    async def scenario():
        late = Scripted(
            (2, "Plumber A, how can I help?"),
            (12, "I can come at 10 AM. The repair is 400 rupees."),
            (2, "Yes, there is a visit charge of 350 rupees."),
        )
        run = Run(only="A", A=late)
        run.fan_out.start(PROBLEM, TOMORROW)
        await asyncio.sleep(11.9)
        assert run.states() == "T"
        await asyncio.sleep(1)
        assert run.states() == "O"
        await asyncio.gather(*leg_tasks())
        assert run.states() == "D"
        assert values(run.leg("A")) == (at(31, 10), 400, 350)
        assert run.actions("A") == [OFFER, EXTRAS, HangUp()]
        assert len(run.model.calls) == 3

    run_fast(scenario())


@pytest.mark.parametrize(
    "lines, ended_at, reason",
    [
        ([(2, "Please hold.")], 62, "on hold too long"),
        ([], 70, "on hold too long"),  # 10 silent seconds, then 60 on hold
        ([(2, "Please hold."), (50, "Hello?"), (2, "Please hold."), (59, "Hello?"), (9, "Hm?")], 120, "took too long"),
    ],
)
def test_giving_up(lines, ended_at, reason, caplog):
    async def scenario():
        run = await Run(only="A", A=Scripted(*lines)).finish()
        return run, asyncio.get_running_loop().time()

    caplog.set_level(logging.INFO)
    run, time = run_fast(scenario())
    assert (run.states(), time) == ("F", pytest.approx(ended_at))
    assert f"Plumber A: failed: {reason}" in caplog.text
    assert run.actions("A")[-1] == HangUp()


# ---------- 5. Menus ----------

WRONG = line_reading("menu", digit=(1, "Press 1 for new bathrooms"))


def test_a_wrong_digit_brings_the_menu_back_and_the_right_one_follows():
    run = finish(FakeListening(B=[WRONG]), only="B")
    assert run.actions("B") == [1, OFFER, 2, OFFER, EXTRAS, HangUp()]
    assert run.states() == "D" and run.leg("B").facts.total == 600


def test_two_wrong_digits_end_the_leg():
    run = finish(FakeListening(B=[WRONG, WRONG]))
    assert run.actions("B") == [1, OFFER, 1, OFFER, HangUp()]
    assert run.states() == "DFD"


def test_a_menu_without_a_usable_digit_never_gets_a_guess():
    unread = line_reading("menu", digit=(7, "Press 2 for repairs"))
    run = finish(FakeListening(B=[unread] * 3), only="B")
    assert run.actions("B") == [OFFER, OFFER, HangUp()] and run.states() == "F"


# ---------- 6 and 7. Facts that fail their check ----------

INVENTED = line_reading(slot=((10, 0, "am"), "at 10 AM"), price=(400, "only 400 rupees"))
WRONG_AMOUNT = line_reading(slot=((10, 0, "am"), "at 10 AM"), price=(300, "400 rupees"))


@pytest.mark.parametrize("bad", [INVENTED, WRONG_AMOUNT])
def test_a_dropped_fact_is_asked_for_once_more(bad):
    run = finish(FakeListening(A=[RIGHT, bad]), only="A")
    assert run.actions("A") == [OFFER, OFFER, EXTRAS, HangUp()]
    assert values(run.leg("A")) == (at(31, 10), 400, 350)

    run = finish(FakeListening(A=[RIGHT, bad, bad]), only="A")
    assert run.actions("A") == [OFFER, OFFER, EXTRAS, HangUp()]
    assert values(run.leg("A")) == (at(31, 10), None, 350) and run.leg("A").facts.total is None


def test_neither_a_time_nor_a_price_is_a_failure():
    nothing = line_reading("unclear")
    run = finish(FakeListening(A=[RIGHT, nothing, nothing]), only="A")
    assert run.actions("A") == [OFFER, OFFER, HangUp()] and run.states() == "F"


def test_extras_never_answered():
    nothing = line_reading("unclear")
    run = finish(FakeListening(A=[RIGHT, RIGHT, nothing, nothing]), only="A")
    assert run.actions("A") == [OFFER, EXTRAS, EXTRAS, HangUp()]
    assert run.states() == "D" and run.leg("A").facts.total is None
    line = news(run.fan_out.snapshot(), NOW)
    assert line.endswith("for 400 rupees, but I couldn't confirm whether there are extra charges.")
    assert "total" not in line


# ---------- 8 and 9. Failed requests and the limiter ----------


class RateLimited(Exception):
    code = 429


def invalid_reply():
    try:
        parse_line("{}")
    except ValueError as error:
        return error


@pytest.mark.parametrize("failure", [HANG, RateLimited(), invalid_reply()], ids=["timeout", "429", "invalid reply"])
def test_a_failed_request_is_retried_and_two_fail_only_that_leg(failure):
    assert finish(FakeListening(A=[failure])).states() == "DDD"
    run = finish(FakeListening(A=[failure, failure]))
    assert run.states() == "FDD" and len(run.model.requests("A")) == 2


def test_two_calls_share_the_limiter():
    async def scenario():
        limiter = Limiter()
        first, second = Run(limiter=limiter), Run(limiter=limiter)
        await asyncio.gather(first.finish(), second.finish())
        assert first.states() == second.states() == "DDD"
        return sorted(call[2] for run in (first, second) for call in run.model.calls)

    starts = run_fast(scenario())
    assert len(starts) == 18
    assert starts[9] < 60 <= starts[10]
    assert all(later - earlier >= 60 - 1e-6 for earlier, later in zip(starts, starts[10:]))


# ---------- Starting and stopping ----------


def test_stopping_leaves_nothing_behind(caplog):
    async def scenario():
        run = Run(FakeListening(A=[HANG]))
        run.fan_out.start(PROBLEM, TOMORROW)
        await asyncio.sleep(5)
        await run.fan_out.stop()
        assert leg_tasks() == []
        logged = caplog.messages
        assert [f"Plumber {letter}: stopped" in logged for letter in "ABC"] == [True] * 3
        count = len(logged)
        await asyncio.sleep(200)
        assert len(caplog.messages) == count

    caplog.set_level(logging.INFO, "uvicorn.error.legwork")
    run_fast(scenario())


def test_starting_again_replaces_the_legs():
    async def scenario():
        run = Run()
        run.fan_out.start(PROBLEM, TOMORROW)
        await asyncio.sleep(5)
        old = leg_tasks()
        run.fan_out.start("a blocked sink", when(day="friday"))
        await asyncio.sleep(1)
        assert all(task.cancelled() for task in old) and len(leg_tasks()) == 3
        await asyncio.gather(*leg_tasks())
        assert run.states() == "DDD"
        assert "a blocked sink" in run.leg("A").transcript[1].text
        assert run.leg("A").facts.slot.value == at(1, 10, month=1, year=2027)

    run_fast(scenario())


def test_only_actions_go_out():
    async def scenario():
        run = Run(only="A")
        run.fan_out.start(PROBLEM, TOMORROW)
        leg = run.fan_out._legs[0]
        with pytest.raises(TypeError):
            await leg._send("Book it for 5 PM, please.")
        assert run.actions("A") == []
        await run.fan_out.stop()

    run_fast(scenario())


# ---------- 14. Slots ----------


@pytest.mark.parametrize(
    "now, said, slots, fits",
    [
        # Outside the caller's hours.
        (NOW, {"day": "friday", "part": "evening"}, [at(1, h, m, 1, 2027) for h, m in ((10, 0), (15, 0), (11, 30))], [False] * 3),
        # At noon, 10 AM and 11:30 AM have passed.
        (at(30, 12), {"day": "today"}, [at(31, 10), at(30, 15), at(31, 11, 30)], [False, True, False]),
        # Exactly 10 AM has passed too.
        (NOW, {"day": "today"}, [at(31, 10), at(30, 15), at(30, 11, 30)], [False, True, True]),
        (at(30, 9), {"day": "as_soon_as_possible"}, [at(30, 10), at(30, 15), at(30, 11, 30)], [True] * 3),
        # After closing time, "as soon as possible" is tomorrow.
        (at(30, 21), {"day": "as_soon_as_possible"}, [at(31, 10), at(31, 15), at(31, 11, 30)], [True] * 3),
    ],
)  # fmt: skip
def test_slots(now, said, slots, fits):
    legs = finish(now=lambda: now, asked=when(now, **said)).fan_out.snapshot()
    assert [leg.facts.slot.value for leg in legs] == slots
    assert [leg.fits for leg in legs] == fits


# ---------- 11 and 15. With the caller ----------


async def say(agent, text):
    return "".join([piece async for piece in agent.reply(text) if isinstance(piece, str)])


FIRST = "This is Asha Example on 90000 00000, my kitchen tap is leaking, come tomorrow morning"


def test_no_name_or_number_reaches_a_leg():
    async def scenario():
        run = Run()
        agent = CallerAgent(FakeUnderstanding(brief), Clock(), run.fan_out)
        await say(agent, FIRST)
        assert await say(agent, "Yes") == CONFIRMED
        await asyncio.gather(*leg_tasks())
        actions = [action for plumber in run.plumbers.values() for action in plumber.actions]
        sent = " ".join(f"{action!r} {words(action, NOW)}" for action in actions)
        read = " ".join(line.text for _, lines, _ in run.model.calls for line in lines)
        assert "a leaking kitchen tap" in sent
        for secret in ("asha", "example", "90000", "9000000000"):
            assert secret not in (sent + read).casefold()
        assert "9000000000" not in (sent + read).replace(" ", "")
        await agent.close()

    brief = reading(
        problem=PROBLEM, words="kitchen tap is leaking", when=timing("tomorrow", "tomorrow morning", part="morning")
    )
    run_fast(scenario())


def test_asking_to_book_a_plumber_is_not_a_new_problem():
    """From a real call: the model shortened the problem, with nothing new said about it."""

    async def scenario():
        run = Run()
        agent = CallerAgent(FakeUnderstanding(fixer, tap), Clock(), run.fan_out)
        await say(agent, "I need a water tap fixer tomorrow morning")
        assert await say(agent, "Yes") == CONFIRMED
        await asyncio.sleep(5)
        legs = leg_tasks()
        assert await say(agent, "I want to book plumber A") == news(run.fan_out.snapshot(), NOW)
        assert agent.confirmed.problem == "a water tap fixer"
        assert len(legs) == 3 and set(leg_tasks()) == set(legs)
        await asyncio.gather(*legs)
        assert run.states() == "DDD"

    when = timing("tomorrow", "tomorrow", part="morning")
    fixer = reading(problem="a water tap fixer", words="water tap fixer", when=when)
    tap = reading(problem="a water tap", words="water tap", when=when)
    run_fast(scenario())
