# Character Hotline

**A phone number a novel's character actually answers.**

Twilio Voice AI Hackathon 2027 — Track 2 (The Voice-First NPC).

Readers dial a real phone number and talk to a character from a published novel.
The character speaks only from where the reader is in the book, remembers the
caller across calls, and can call them back. Built on **Twilio Conversation
Relay** (speech in, speech out, turn-taking, barge-in) with a FastAPI backend
and a pluggable LLM (Gemini by default, OpenAI-compatible optional).

```
caller ──PSTN──▶ Twilio number ──POST /voice──▶ TwiML <Connect><ConversationRelay>
                                                        │  wss://…/ws
                                                        ▼
                                    RelaySession ──▶ LLM (tools) ──▶ SQLite
                                                        │
                                        text tokens ◀───┘  (spoken by Twilio)
```

## Why it is not a chatbot on a phone line

| | Ordinary phone bot | Character Hotline |
|---|---|---|
| Knows the story | no | **reader progress** decides what the character may say |
| Spoilers | leaks them | deterministic **spoiler guard** rewrites any premature reveal |
| Memory | per call | **per caller, across calls** (`remember` tool → SQLite) |
| Direction | inbound only | character **calls the reader back** (`promise_callback` → Twilio REST) |
| Who it serves | generic support | **authors** get a reader channel; readers get the story after the story |

## Run it in two minutes (no Twilio, no API key)

```bash
pip install -r requirements.txt
python -m scripts.simulate --phone +821012345678
# or a scripted pass:
python -m scripts.simulate --script "hi|I'm at chapter 5|how does it end|remember me: I teach English|call me back in 2 minutes"
```

The simulator feeds the same Conversation Relay messages the carrier would, and
the default `StubLLM` follows the same tool protocol, so memory, progress and the
spoiler guard all behave exactly as on a live call.

```bash
pip install -r requirements-dev.txt
pytest -q          # 9 protocol / tool / guard / signature tests
```

## Run the real service

```bash
cp .env.example .env          # fill in what you have
uvicorn app.main:app --port 8000
curl localhost:8000/healthz
```

Expose it with `ngrok http 8000` for development, or deploy with `render.yaml`.

### Twilio console steps (once per deployment)

1. **Communications → Voice → Settings → Privacy & Security**: accept the
   predictive/generative AI/ML addendum (required before Conversation Relay works).
2. **Numbers & senders**: buy a voice number.
3. On the number: *Voice configuration* → **Webhook**, `https://<host>/voice`, `POST`.
4. Set `PUBLIC_HOST`, `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`.
5. Call the number. The character answers.

## Environment

| Variable | What it does |
|---|---|
| `PUBLIC_HOST` | host Twilio reaches, no scheme (`abc.onrender.com`); used to build `wss://…/ws` |
| `PUBLIC_SCHEME` | `https` (default) or `http` for local |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` | REST calls (callback, SMS) + request signature validation |
| `TWILIO_FROM_NUMBER` | the number the character calls/texts from |
| `LLM_PROVIDER` | `stub` (default) / `gemini` / `openai` |
| `LLM_MODEL` | e.g. `gemini-2.5-flash`, `gpt-4o-mini` |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | provider key (never commit) |
| `PERSONA_PATH` | character bible JSON (default `personas/miso.json`) |
| `VALIDATE_TWILIO_SIGNATURE` | `1` (default) — checks `X-Twilio-Signature` on webhook and WebSocket |
| `DATABASE_PATH` | SQLite file (default `data/hotline.sqlite3`) |

## The character is a file

`personas/miso.json` holds everything that makes the character: bio, world
facts, speaking rules, greeting, per-chapter spoiler rules with in-character
deflections. Swap the JSON and the same engine answers as another character,
which is the product story for authors: **write the character once, give it a
number**.

```json
{
  "spoilers": [
    { "id": "ending", "phrases": ["how does it end"],
      "reveal_after_chapter": 24, "deflection": "The ending? I haven't lived that yet." }
  ]
}
```

## Project layout

```
app/
  main.py      FastAPI: /voice TwiML, /ws relay, /calls/outbound, /demo
  relay.py     Conversation Relay session (setup/prompt/interrupt/error), tool loop, speech chunks
  persona.py   persona loading, prompt assembly, deterministic spoiler guard
  tools.py     tool schemas + execution (get_reader_state, set_progress, remember,
               promise_callback, send_followup_text)
  llm.py       Stub / Gemini / OpenAI-compatible providers
  store.py     SQLite: readers, memories, calls, callbacks
  config.py    environment
personas/      character bibles
scripts/       offline simulator
tests/         protocol, tools, spoiler guard, signature
docs/          architecture write-up (the optional submission item)
```

## Operational notes

- **Latency**: replies are capped at ~60 words and emitted in ~90-character
  speech chunks; the next step is true token streaming from the provider
  (`app/llm.py` `reply()` → async generator) so the first audio lands sooner.
- **Interruptions**: Twilio sends `interrupt` with `utteranceUntilInterrupt`;
  the session records it so the model can be told what was actually heard.
- **Reconnect**: TwiML sets `applicationReconnect="true"`; the session id and
  `callSid` stay stable, so a dropped socket resumes the same conversation.
- **Cost** (list price): Conversation Relay $0.07/min + inbound $0.0085/min +
  $1.15/month per US local number → about $0.24 for a three-minute demo call.

## License

MIT — see `LICENSE`.
