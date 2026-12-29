"""Sends made-up conversations to the real Gemini and checks what it understood.

    uv run --env-file .env python scripts/check_understanding.py [--save]

It takes a little over a minute, to stay under 15 requests a minute, and uses 16 of the day's requests.
--save writes the raw replies to tests/gemini_replies.json, where a test reads them.

Only made-up details belong here: Google may use what is sent on the free tier to improve its products.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from legwork.agent import GREETING  # noqa: E402
from legwork.caller import MODEL_TIMEOUT, Question  # noqa: E402
from legwork.understanding import (  # noqa: E402
    DEFAULT_MODEL,
    Facts,
    GeminiUnderstanding,
    Turn,
    check,
    gemini_client,
    parse,
)

SAVE_TO = ROOT / "tests" / "gemini_replies.json"
SECONDS_BETWEEN_STARTS = 4.3
NOW = datetime(2026, 12, 30, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))  # a Wednesday; the tests use the same time

ASK_PROBLEM = Question.PROBLEM.value[0]
ASK_DAY = Question.DAY.value[0]
NOT_PLUMBING = Question.NOT_PLUMBING.value[0]
READ_BACK = (
    "You need a plumber tomorrow morning for a leaking kitchen tap. Shall I contact three demo plumbers for you?"
)


@dataclass(frozen=True)
class Case:
    name: str
    turns: tuple[str, ...]  # after the greeting: the caller, Legwork, the caller, and so on
    topic: str = "plumbing"
    problem: tuple[str, ...] | None = None  # words the phrase must contain; "a|b" accepts either
    start: str | None = None  # "12-31 08:00"
    end: str | None = None
    asap: bool = False
    answer: str = "none"


CASES = [
    Case(
        "complete first sentence",
        ("I need a plumber tomorrow morning for a leaking tap.",),
        problem=("leak", "tap"), start="12-31 08:00", end="12-31 12:00",
    ),
    Case("missing day", ("My kitchen sink is blocked.",), problem=("sink",)),
    Case("missing problem", ("I need a plumber on Friday.",), start="01-01 08:00", end="01-01 20:00"),
    Case(
        "a trade is not a problem",
        ("I need a water tap fixer tomorrow morning.",),
        start="12-31 08:00", end="12-31 12:00",
    ),
    Case("nothing yet", ("Hello, can you hear me?",), topic="unclear"),
    Case(
        "Indian English",
        ("Kindly send one plumber today evening itself, geyser pipe is leaking.",),
        problem=("geyser|water heater",), start="12-30 17:00", end="12-30 20:00",
    ),
    Case(
        "leaking tab",
        ("my kitchen tab is leaking can someone come day after tomorrow",),
        problem=("tap",), start="01-01 08:00", end="01-01 20:00",
    ),
    Case(
        "correction of the day",
        ("I need a plumber tomorrow morning, my kitchen tap is leaking.", READ_BACK, "No, Friday."),
        problem=("leak", "tap"), start="01-01 08:00", end="01-01 12:00", answer="no",
    ),
    Case(
        "yes with a change",
        ("I need a plumber tomorrow morning, my kitchen tap is leaking.", READ_BACK, "Yes, but make it after 3."),
        problem=("leak", "tap"), start="12-31 15:00", end="12-31 20:00", answer="yes",
    ),
    Case(
        "yes in other words",
        ("I need a plumber tomorrow morning, my kitchen tap is leaking.", READ_BACK, "Yes, that will be fine, do it."),
        problem=("leak", "tap"), start="12-31 08:00", end="12-31 12:00", answer="yes",
    ),
    Case("electrician", ("I need an electrician, the fan is not working.",), topic="other"),
    Case(
        "electrician, then plumbing",
        ("I need an electrician tomorrow.", NOT_PLUMBING, "Okay, then my toilet is not flushing, come on 5th January."),
        problem=("toilet|flush",), start="01-05 08:00", end="01-05 20:00",
    ),
    Case("sometime this week", ("The bathroom drain is clogged, please send someone sometime this week.",), problem=("drain",)),
    Case(
        "name and number",
        ("This is Asha Example, my number is 90000 00000, there is water leaking under the sink, come tomorrow before noon.",),
        problem=("sink|leak",), start="12-31 08:00", end="12-31 12:00",
    ),
    Case(
        "as soon as possible",
        ("Pipe has burst, water is everywhere, please send somebody immediately!",),
        problem=("burst", "pipe"), start="12-30 10:00", end="12-30 20:00", asap=True,
    ),
    Case(
        "one sentence in pieces",
        ("I need a plumber", ASK_PROBLEM, "flush tank is", ASK_PROBLEM, "leaking", ASK_DAY, "Saturday between 10 and 2"),
        problem=("tank",), start="01-02 10:00", end="01-02 14:00",
    ),
]  # fmt: skip


def to_turns(texts: tuple[str, ...]) -> list[Turn]:
    speakers = ("caller", "legwork")
    return [Turn("legwork", GREETING, NOW)] + [Turn(speakers[i % 2], text, NOW) for i, text in enumerate(texts)]


def expected(case: Case) -> dict:
    return {
        "topic": case.topic,
        "problem": case.problem and " + ".join(case.problem),
        "start": case.start,
        "end": case.end,
        "asap": case.asap,
        "answer": case.answer,
    }


def actual(facts: Facts) -> dict:
    when = facts.when
    return {
        "topic": facts.topic,
        "problem": facts.problem,
        "start": when and f"{when.start:%m-%d %H:%M}",
        "end": when and f"{when.end:%m-%d %H:%M}",
        "asap": bool(when and when.asap),
        "answer": facts.answer,
    }


def mismatches(case: Case, facts: Facts) -> list[str]:
    """The names of the fields that are not as expected."""
    wanted, found = expected(case), actual(facts)
    wrong = [name for name in wanted if name != "problem" and wanted[name] != found[name]]
    if case.problem is None:
        good = facts.problem is None
    else:
        phrase = (facts.problem or "").casefold()
        good = all(any(option in phrase for option in word.split("|")) for word in case.problem)
        good = good and "asha" not in (facts.problem + facts.problem_words).casefold()
    return wrong if good else ["problem", *wrong]


async def main(save: bool) -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set. See \"Running it\" in the README.")
        return 2
    model = os.environ.get("LEGWORK_MODEL") or DEFAULT_MODEL
    client = gemini_client(api_key)
    gemini = GeminiUnderstanding(client, model)
    times, replies, passed = [], [], 0
    print(f"{len(CASES)} conversations to {model}\n")

    next_start = time.monotonic()
    for case in CASES:
        await asyncio.sleep(max(0, next_start - time.monotonic()))
        started = time.monotonic()
        next_start = started + SECONDS_BETWEEN_STARTS
        turns = to_turns(case.turns)
        raw, facts, wrong = None, None, []
        try:
            async with asyncio.timeout(MODEL_TIMEOUT):
                raw = await gemini.fetch(turns)
            milliseconds = round((time.monotonic() - started) * 1000)
            times.append(milliseconds)
            facts = check(parse(raw), turns, NOW)
            wrong = mismatches(case, facts)
            note = f"wrong: {', '.join(wrong)}" if wrong else ""
        except TimeoutError:
            note = f"no reply in {MODEL_TIMEOUT:g} s"
        except ValidationError:
            note = "invalid reply"
        except Exception as error:
            note = f"{type(error).__name__} {getattr(error, 'code', '')}".strip()
        good = facts is not None and not wrong
        passed += good
        if facts is not None:
            replies.append({"name": case.name, "passed": good, "raw": raw})

        took = f"{milliseconds} ms" if raw is not None else "-"
        print(f"{'PASS' if good else 'FAIL'}  {case.name}  ({took})  {note}")
        print(f"      expected  {expected(case)}")
        print(f"      actual    {actual(facts) if facts else None}")

    await client.aio.aclose()
    client.close()
    print(f"\n{passed} of {len(CASES)} passed")
    if times:
        print(f"median {statistics.median(times):.0f} ms, slowest {max(times)} ms, over {len(times)} replies")
    if save and replies:
        document = {"source": f"recorded from {model}", "replies": replies}
        SAVE_TO.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        print(f"Saved {len(replies)} replies to {SAVE_TO.relative_to(ROOT)}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check what the real Gemini understands")
    parser.add_argument("--save", action="store_true", help="write the raw replies to tests/gemini_replies.json")
    sys.exit(asyncio.run(main(parser.parse_args().save)))
