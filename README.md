# Legwork

Legwork is a voice agent that phones around for you. You say what you need once. It contacts three businesses at the same time, tells you what it hears, takes changes while the calls are still open, and connects you to the one you pick.

Built for Track 1 of the [Twilio Voice AI Hackathon](https://twilio.devpost.com/).

> **Status: in development.** This README describes the design being built. The table under [Features](#features) shows what works today.

The three businesses are demo agents written for this project. Legwork never contacts real businesses.

## What a finished call looks like

1. The caller says, "I need a plumber tomorrow morning for a leaking tap."
2. Legwork reads the brief back in one sentence and asks for one missing detail.
3. It contacts three businesses in parallel. One quotes a price with a catch, one answers with a phone menu, and one puts Legwork on hold.
4. Results reach the caller one at a time, only when nobody is speaking.
5. The caller says, "Skip anyone after noon." The calls still open change their questions.
6. Legwork sums up what it found and asks which business to connect.
7. The caller picks one, and Legwork hands over with a short introduction.
8. A four-digit code opens a report where every claim sits beside the words it came from.

## Architecture

```mermaid
flowchart TB
    Browser["Browser harness<br/>Chrome speech in and out"]
    Relay["Twilio Conversation Relay<br/>phone calls"]
    Evals["Eval runner<br/>text only"]

    subgraph Server["FastAPI server"]
        WS["WebSocket endpoint<br/>Conversation Relay messages"]
        Caller["Caller agent<br/>brief, update queue, handoff"]
        Orch["Orchestrator<br/>starts legs, merges facts, applies changes"]
        Gate{"Approval gate"}
        Store[("In-memory call state<br/>brief, transcripts, facts, approvals")]
        LegA["Leg agent A"]
        LegB["Leg agent B"]
        LegC["Leg agent C"]
        Report["Report page"]
    end

    subgraph Businesses["Demo businesses, state machines"]
        BizA["Price with a catch"]
        BizB["Phone menu"]
        BizC["Puts you on hold"]
    end

    Gemini["Gemini Flash-Lite"]

    Browser <--> WS
    Relay <-.->|"when Twilio is connected"| WS
    Evals <--> WS
    WS <--> Caller
    Caller <--> Orch
    Orch <--> Store
    Orch <--> LegA
    Orch <--> LegB
    Orch <--> LegC
    LegA --> Gate
    LegB --> Gate
    LegC --> Gate
    Gate --> BizA
    Gate --> BizB
    Gate --> BizC
    Store --> Report
    Caller -.-> Gemini
    LegA -.-> Gemini
    LegB -.-> Gemini
    LegC -.-> Gemini
```

Replies from the businesses go straight back to the leg agents. Only outgoing messages pass through the gate.

| Part | Job |
| --- | --- |
| WebSocket endpoint | Receives what the caller said and streams back words to speak, in [Conversation Relay's message format](https://www.twilio.com/docs/voice/conversationrelay/websocket-messages). |
| Caller agent | Runs the conversation with the caller: the brief, queued updates, changes and the handoff question. |
| Orchestrator | Starts the three legs, merges their results and passes changes to the legs still open. |
| Leg agent | Talks to one business. Asks the brief's questions, answers menus with digits and treats long silence as hold. |
| Approval gate | Checks every outgoing leg message in code before it is sent. |
| Demo businesses | State machines that decide the price, hours and menu, so every run is repeatable. |
| Call state | One in-memory store for the brief, transcripts, facts and approvals. |

## Design decisions

**Text in, text out.** Conversation Relay handles speech-to-text and text-to-speech, so the server only deals in text. The browser harness and the eval runner send the same messages, so all three use the same core.

**The model understands and code decides.** Gemini turns speech into structured data, such as a brief or a quoted price. Code chooses the next action. A leg can only take actions from a fixed list: ask a question, press digits, wait or end the call.

**Approval is not a prompt.** Booking, paying and sharing the caller's name or number are blocked until the caller says yes on the live call. Leg agents are not given the name or number before then, so they have nothing to leak.

**No source, no claim.** Every fact points to a span of that call's transcript. A fact without one is dropped before the caller hears it.

**Updates wait their turn.** Results go into a queue and are spoken one at a time at a turn boundary, never over the caller.

**One failure rule.** If the model times out, Legwork says a fixed holding line and retries once. A leg that still fails is reported as failed, never guessed.

## Features

| | Feature | Status |
| --- | --- | --- |
| H | Browser harness and text-only mode | Planned |
| F1 | Brief: read back the need and ask one missing detail | Planned |
| F2 | Fan-out: three businesses in parallel | Planned |
| F3 | Live updates at turn boundaries | Planned |
| F4 | Changes during open calls | Planned |
| F5 | Approval gate in code | Planned |
| F6 | Summary tied to transcript spans | Planned |
| F7 | Handoff to the chosen business | Planned |
| F8 | Report page opened with a four-digit code | Planned |
| F9 | Eval harness | Planned |

## Results

No numbers yet. The eval harness will report task success rate, p50 and p95 response latency, and recovery after the caller interrupts.

## Stack

Python, FastAPI, WebSockets and Gemini Flash-Lite. The browser harness uses Chrome's built-in speech recognition and synthesis.

## Running it

You need [uv](https://docs.astral.sh/uv/) and Google Chrome. uv installs Python 3.11 or newer if you don't have it.

Install:

```bash
uv sync
```

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). The free tier is enough. Then create `.env` and put the key in it as `GEMINI_API_KEY`:

```bash
cp .env.example .env
```

Run, then open <http://127.0.0.1:8000> in Chrome and press **Start call**:

```bash
uv run --env-file .env uvicorn legwork.app:app
```

Test:

```bash
uv run pytest
```

The tests need no key and no network. To check what the real Gemini understands, which takes about a minute:

```bash
uv run --env-file .env python scripts/check_understanding.py
```

To run the three demo plumbers against the real Gemini once, which takes about half a minute:

```bash
uv run --env-file .env python scripts/check_legs.py
```

Add `--save` to write the raw replies to `tests/leg_replies.json`, where a test reads them. Wait a minute between the two scripts, and between a script and a call, because they share the rate limit.

- Wear headphones. Otherwise the microphone hears Legwork and Legwork interrupts itself.
- The language is `en-US`. For Indian English, open <http://127.0.0.1:8000/?lang=en-IN>.
- Chrome may send microphone audio to a web service to recognize speech.
- Without a microphone, type in the text box instead.
- Say what is wrong and when you want a plumber, for example "I need a plumber tomorrow morning for a leaking tap". Say "yes" when Legwork asks whether to contact the demo plumbers.
- Then say "any news?" whenever you like. Legwork gives the results of the plumbers it has finished with, and says who is still talking or has it on hold. It does not speak up by itself yet. Say "goodbye" to have Legwork end the call.
- One full call uses about 12 Gemini requests, and the free tier allows roughly 15 a minute. Wait a minute between calls.
- On the free tier, Google may use what you say to improve its products. Use made-up details.
- Days and times are in `Asia/Kolkata`. Set `LEGWORK_TIMEZONE` in `.env` to change that, and `LEGWORK_MODEL` to use another model.

## License

[MIT](LICENSE)
