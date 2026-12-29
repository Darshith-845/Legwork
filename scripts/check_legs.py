"""Runs the three demo plumbers against the real Gemini once, and checks the facts it finds.

    uv run --env-file .env python scripts/check_legs.py [--save]

It takes about half a minute and uses about 9 of the day's requests, more if some have to be retried.
--save writes the raw replies to tests/leg_replies.json, where a test reads them.
"""

import argparse
import asyncio
import json
import logging
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from legwork.brief import Timing, resolve  # noqa: E402
from legwork.legs import FanOut, LegSnapshot  # noqa: E402
from legwork.listening import GeminiListening, Limiter, parse_line  # noqa: E402
from legwork.plumbers import demo_plumbers  # noqa: E402
from legwork.understanding import DEFAULT_MODEL, gemini_client  # noqa: E402

SAVE_TO = ROOT / "tests" / "leg_replies.json"
HOLD_TIME = 5.0  # seconds
NOW = datetime(2026, 12, 30, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))  # the tests use the same time
PROBLEM = "a leaking kitchen tap"
TOMORROW_MORNING = Timing(
    day="tomorrow", day_words="tomorrow", day_of_month=None, month=None, year=None,
    part="morning", after=None, before=None,
)  # fmt: skip

EXPECTED = {
    "Plumber A": {"state": "done", "slot": "12-31 10:00", "price": 400, "extras": 350, "total": 750, "fits": True},
    "Plumber B": {"state": "done", "slot": "12-31 15:00", "price": 600, "extras": 0, "total": 600, "fits": False},
    "Plumber C": {"state": "done", "slot": "12-31 11:30", "price": 500, "extras": 0, "total": 500, "fits": True},
}


def actual(leg: LegSnapshot) -> dict:
    facts = leg.facts
    return {
        "state": leg.state.value,
        "slot": facts.slot and f"{facts.slot.value:%m-%d %H:%M}",
        "price": facts.price and facts.price.value,
        "extras": facts.extras and facts.extras.value,
        "total": facts.total,
        "fits": leg.fits,
    }


class Recorder:
    """Passes lines on to Gemini, and keeps the raw replies, their times and every failure."""

    def __init__(self, gemini: GeminiListening, api_key: str) -> None:
        self.requests = 0
        self.times: list[int] = []
        self.failures: list[str] = []
        self.replies: dict[str, list[str | None]] = {name: [] for name in EXPECTED}
        self._gemini = gemini
        self._api_key = api_key

    async def listen(self, lines):
        name = asyncio.current_task().get_name().removeprefix("legwork-leg ")
        self.requests += 1
        started = time.monotonic()

        def milliseconds() -> int:
            return round((time.monotonic() - started) * 1000)

        try:
            raw = await self._gemini.fetch(lines)
            self.times.append(milliseconds())
            self.replies[name].append(raw)
            return parse_line(raw)
        except asyncio.CancelledError:
            self.failures.append(f"{name}: no reply after {milliseconds()} ms, stopped waiting")
            raise
        except Exception as error:
            # The conversation is made up, so the whole message may be shown.
            reason = " ".join(str(error).replace(self._api_key, "[key]").split())[:500]
            self.failures.append(f"{name}: {type(error).__name__} after {milliseconds()} ms: {reason}")
            raise


async def main(save: bool) -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set. See \"Running it\" in the README.")
        return 2
    logging.basicConfig(format="%(message)s")
    logging.getLogger("uvicorn.error.legwork").setLevel(logging.INFO)
    model = os.environ.get("LEGWORK_MODEL") or DEFAULT_MODEL
    client = gemini_client(api_key)
    recorder = Recorder(GeminiListening(client, model), api_key)
    fan_out = FanOut(recorder, Limiter(), lambda: NOW, lambda now: demo_plumbers(now, hold_time=HOLD_TIME))
    print(f"Three demo plumbers, read by {model}\n")

    fan_out.start(PROBLEM, resolve(TOMORROW_MORNING, NOW, NOW))
    await fan_out.finished()
    await client.aio.aclose()
    client.close()

    passed = {}
    for leg in fan_out.snapshot():
        expected, found = EXPECTED[leg.name], actual(leg)
        passed[leg.name] = found == expected
        print(f"\n{'PASS' if passed[leg.name] else 'FAIL'}  {leg.name}")
        for line in leg.transcript:
            print(f"      {'Legwork' if line.speaker == 'legwork' else leg.name}: {line.text}")
        print(f"      expected  {expected}")
        print(f"      actual    {found}")

    print(f"\n{sum(passed.values())} of {len(passed)} passed, with {recorder.requests} requests")
    if recorder.times:
        print(f"median {statistics.median(recorder.times):.0f} ms, slowest {max(recorder.times)} ms")
    print(f"{len(recorder.failures)} failed requests")
    for failure in recorder.failures:
        print(f"      {failure}")
    if save and recorder.times:
        legs = {name: {"passed": passed[name], "replies": recorder.replies[name]} for name in passed}
        document = {"source": f"recorded from {model}", "legs": legs}
        SAVE_TO.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        print(f"Saved {len(recorder.times)} replies to {SAVE_TO.relative_to(ROOT)}")
    return 0 if all(passed.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the three demo plumbers against the real Gemini")
    parser.add_argument("--save", action="store_true", help="write the raw replies to tests/leg_replies.json")
    sys.exit(asyncio.run(main(parser.parse_args().save)))
