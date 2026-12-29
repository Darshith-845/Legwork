import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import NOW, at, reading, timing
from pydantic import ValidationError

from legwork.understanding import GeminiUnderstanding, Turn, check, gemini_client, parse, said_since
from scripts.check_understanding import CASES, mismatches, to_turns

SAVED = json.loads((Path(__file__).parent / "gemini_replies.json").read_text())


def turns(*texts):
    return [Turn("caller", text, NOW) for text in texts]


def test_quotes_ignore_case_punctuation_and_spacing_and_may_span_two_prompts():
    said = turns("My kitchen tap, is LEAKING!", "for tomorrow", "morning")
    found = reading(
        problem="a leaking kitchen tap",
        words="my kitchentap is leaking",
        when=timing("tomorrow", "for tomorrow morning", part="morning"),
    )
    facts = check(found, said, NOW)
    assert (facts.problem, facts.when.start) == ("a leaking kitchen tap", at(31, 8))


@pytest.mark.parametrize("quote", ["a burst pipe", "", None, "?!"])
def test_invented_quotes_drop_only_their_own_field(quote):
    said = turns("my tap is leaking, come tomorrow")
    good_day = timing("tomorrow", "tomorrow")
    facts = check(reading(problem="a burst pipe", words=quote, when=good_day), said, NOW)
    assert (facts.problem, facts.problem_words) == (None, None) and facts.when
    facts = check(reading(problem="a leaking tap", words="tap is leaking", when=timing("friday", quote)), said, NOW)
    assert facts.problem and facts.when is None


def test_legworks_own_words_are_not_a_quote():
    said = [Turn("legwork", "For example, tomorrow morning.", NOW), *turns("my tap is leaking")]
    assert check(reading(when=timing("tomorrow", "tomorrow")), said, NOW).when is None


@pytest.mark.parametrize(
    "phrase, words",
    [
        ("a leaking tap, call 90000 00000", "tap is leaking"),
        ("a leaking tap 900-0000", "tap is leaking"),
        ("a leaking tap", "tap is leaking call me on 90000 00000"),
    ],
)
def test_phone_numbers_never_reach_the_brief(phrase, words):
    said = turns("my tap is leaking call me on 90000 00000")
    assert check(reading(problem=phrase, words=words), said, NOW).problem is None


@pytest.mark.parametrize(
    "phrase, cleaned",
    [
        ("a leaking tap.", "a leaking tap"),
        ("a leaking\n tap", "a leaking tap"),
        ("a leak in flat 123456", "a leak in flat 123456"),
        ("a leaking tap " + "very " * 30, ("a leaking tap " + "very " * 13).strip()),
        ("x" * 81, "x" * 80),
        ("  ", None),
    ],
)
def test_problem_phrase_is_one_short_line(phrase, cleaned):
    problem = check(reading(problem=phrase, words="tap"), turns("tap"), NOW).problem
    assert problem == cleaned and len(problem or "") <= 80


@pytest.mark.parametrize(
    "quote, since",
    [
        ("leaking tap", False),
        ("burst pipe", True),
        ("Sink!", True),  # said before and after: the latest counts
        ("tap and a burst", True),  # only its end came after
        ("shall I", False),
        ("a flood", False),
        (None, False),
    ],
)
def test_whether_a_quote_was_said_after_a_turn(quote, since):
    read_back = Turn("legwork", "Shall I?", NOW)
    said = [*turns("My sink and a leaking tap"), read_back, *turns("and a burst pipe under the sink")]
    assert said_since(quote, said, read_back) == since


GOOD = reading().model_dump()


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "not json",
        "[]",
        "{}",
        json.dumps(GOOD | {"topic": "gardening"}),
        json.dumps(GOOD | {"when": timing("next week")}),
        json.dumps(GOOD | {"when": timing("tomorrow", "x", after=(25, 0, "am"))}),
    ],
)
def test_a_reply_that_does_not_fit_is_refused(raw):
    parse(json.dumps(GOOD))
    with pytest.raises(ValidationError):
        parse(raw)


def test_the_request_to_gemini():
    async def generate_content(**request):
        requests.append(request)
        return SimpleNamespace(text=json.dumps(GOOD))

    requests = []
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    said = [Turn("legwork", "Hi.", NOW), Turn("caller", 'नल "leak"', NOW)]
    assert asyncio.run(GeminiUnderstanding(client, "some-model").understand(said)).model_dump() == GOOD

    [request] = requests
    config = request["config"]
    assert request["model"] == "some-model"
    assert json.loads(request["contents"]) == [
        {"speaker": "legwork", "text": "Hi."},
        {"speaker": "caller", "text": 'नल "leak"'},
    ]
    assert config.response_mime_type == "application/json" and config.response_json_schema["type"] == "object"
    assert config.thinking_config.thinking_level == "MINIMAL"
    assert "data" in config.system_instruction
    assert config.temperature is config.top_p is config.top_k is None


def test_the_sdk_tries_only_once_and_uses_the_given_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "another")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    api = gemini_client("made-up")._api_client
    assert api.api_key == "made-up" and not api.vertexai
    assert api._async_retry.stop.max_attempt_number == 1


@pytest.mark.parametrize("saved", SAVED["replies"], ids=lambda saved: saved["name"])
def test_saved_replies(saved):
    """Written by hand or recorded by scripts/check_understanding.py: see "source" in the file."""
    case = next(case for case in CASES if case.name == saved["name"])
    said = to_turns(case.turns)
    facts = check(parse(saved["raw"]), said, NOW)
    caller = "".join(turn.text for turn in said if turn.speaker == "caller")
    if facts.problem:
        assert len(facts.problem) <= 80 and "90000" not in facts.problem + facts.problem_words
        assert facts.problem_words.casefold().split()[0] in caller.casefold()
    if facts.when:
        assert facts.when.start < facts.when.end and facts.when.spoken(NOW)
    # A recorded reply may be wrong. Then our code must still judge it as it did when it was recorded.
    assert (not mismatches(case, facts)) == saved["passed"]
