# Character Hotline

**A number a novel's character actually answers.**

**Live demo:** <https://this-is-a-tomato-hotline.onrender.com/webcall> — choose a
reading direction and a chapter, press **Call**, and talk. It is a real Twilio
WebRTC call (browser microphone required). The free instance sleeps when idle,
so the first request can take up to a minute.

Twilio Voice AI Hackathon — Track 2 (The Voice-First NPC).

A reader opens a page (or dials a number) and talks, by voice, to **Da-jung** —
the protagonist of *This Is a Tomato* by Celine J. She knows how far the reader
has got, in **either direction**, because the novel is a palindrome: read it
forward and Da-jung walks forward while her sister Hannah walks backward; read
it backward and it is the other way round. She remembers the caller between
calls, and she never says what the reader has not read.

The demo path is **Twilio Client (Voice JS SDK) over WebRTC → TwiML App →
`<Connect><Stream>` (Media Streams)**. That path works on a **trial account with
no card and no identity verification**. Conversation Relay remains as the
upgrade path behind one setting.

```
browser (Voice JS SDK)                         phone (optional)
      │  access token from /token                    │
      ▼                                             ▼
 Twilio Programmable Voice  ◀── TwiML App / number ──► POST /voice
      │  wss media (8 kHz mu-law, both ways)          │
      ▼                                             ▼
 WS /media ── MediaStreamSession ── ConversationEngine ── LLM + tools ── SQLite
      ▲            │  VAD → STT        │  spoiler guard (two clocks)
      └────────────┘  TTS → mu-law     └─ callbacks, SMS, memory
```

## Why it is not a chatbot on a phone line

| | Ordinary phone bot | Character Hotline |
|---|---|---|
| Knows the story | no | **reading direction + chapter** decide what the character may say |
| Spoilers | leaks them | deterministic **spoiler guard** on two clocks (reader's place, character's moment) |
| Memory | per call | **per caller, across calls** (`remember` → SQLite) |
| Direction | inbound only | the character **calls the reader back** (`promise_callback` → Twilio REST) |
| Who it serves | generic support | **authors** get a reader channel; readers get the story after the story |

## Run it in two minutes (no Twilio, no API key)

```bash
pip install -r requirements.txt
python -m scripts.simulate --chapter 5
python -m scripts.simulate --direction backward --chapter 12
python -m scripts.simulate --script "hello|I'm at chapter 5|how does it end|call me back in 2 minutes"
```

The simulator feeds the same Relay messages the transport would, and the default
`StubLLM` follows the same tool protocol, so reading direction, memory, progress
and the spoiler guard all behave exactly as on a live call.

```bash
pip install -r requirements-dev.txt
pytest -q          # 54 tests: reading model, guard, tools, pitch, Media Streams, token
```

## Run the real service

```bash
cp .env.example .env          # fill in what you have
uvicorn app.main:app --port 8000
open http://localhost:8000/webcall
curl localhost:8000/healthz
```

Expose it with `ngrok http 8000` for development, or deploy with `render.yaml`.

### Twilio console steps (WebRTC, no card)

1. **Account → API keys & tokens → Create API key** (Standard). Copy the SID and
   the secret once → `TWILIO_API_KEY_SID`, `TWILIO_API_KEY_SECRET`.
2. **Voice → TwiML → TwiML Apps → Create**: Voice URL
   `https://<host>/voice/webrtc`, method `POST` → `TWILIO_TWIML_APP_SID`.
3. Set `PUBLIC_HOST`, `TWILIO_ACCOUNT_SID`, and the three values above.
4. Open `https://<host>/webcall`, choose a reading direction and chapter, press
   **Call**. The page fetches `/token`, registers `Twilio.Device`, and connects.

For a real conversation there are two ways, and the cheap one is the default
here: **`SPEECH_PROVIDER=free`** turns the caller's voice into text with the
same free `GEMINI_API_KEY` the model uses, and speaks back through Microsoft's
Edge neural voices (`edge-tts` — no key, no quota), with `gTTS` as an automatic
second engine. Nothing in that path is billed. `SPEECH_PROVIDER=openai` +
`OPENAI_API_KEY` is the paid alternative (transcription + `gpt-4o-mini-tts`).
With the stub providers the whole call path still runs — audio is silence and
transcripts come from the stub — which is what the tests and the offline
simulator use.

> **Trial accounts:** Conversation Relay is not included in a trial allowance, so
> `VOICE_MODE=relay` needs an upgraded account. A trial also expires 30 days
> after signup, so restart it before a judging window if the link must stay live.

## Environment

| Variable | What it does |
|---|---|
| `PUBLIC_HOST` | host Twilio reaches, no scheme (`abc.onrender.com`) |
| `PUBLIC_SCHEME` | `https` (default) or `http` for local |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` | REST calls (callbacks, SMS) + webhook signature validation |
| `TWILIO_FROM_NUMBER` | number the character calls/texts from (PSTN only) |
| `TWILIO_API_KEY_SID` / `TWILIO_API_KEY_SECRET` | signs browser access tokens |
| `TWILIO_TWIML_APP_SID` | TwiML App whose Voice URL is `/voice/webrtc` |
| `TOKEN_TTL_SECONDS` | access-token lifetime (default 3600) |
| `VOICE_MODE` | `media` (default, trial-safe) or `relay` (Conversation Relay) |
| `MEDIA_WS_SECRET` | optional shared secret appended to the `/media` WebSocket URL |
| `SPEECH_PROVIDER` | `stub` (default) · `free` (Gemini STT + Edge TTS, $0) · `openai` |
| `TTS_VOICE` | an Edge voice name (`en-US-AriaNeural`, `ko-KR-SunHiNeural`); ignored by the free path unless it ends in `Neural` |
| `GEMINI_STT_MODEL` | Gemini model that reads the audio (default `gemini-3.1-flash-lite`) |
| `FREE_TTS_ENGINE` / `FREE_TTS_FALLBACK` / `FREE_TTS_RATE` | `edge` (default) or `gtts`; fall back to gTTS; speaking rate |
| `STT_MODEL` / `TTS_MODEL` | OpenAI audio models (openai path only) |
| `MEDIA_ENERGY_THRESHOLD` / `MEDIA_SILENCE_MS` / `MEDIA_MIN_SPEECH_MS` | endpointing |
| `LLM_PROVIDER` | `stub` (default) / `gemini` / `openai` |
| `LLM_MODEL` | `gemini-3.1-flash-lite` (default; `gemini-2.5-flash` 404s for new keys), `gpt-4o-mini` |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | provider keys (never commit) |
| `PERSONA_PATH` | character bible (default `personas/dajung.json`) |
| `VALIDATE_TWILIO_SIGNATURE` | `1` (default) — checks `X-Twilio-Signature` on webhooks |
| `DATABASE_PATH` | SQLite file (default `data/hotline.sqlite3`) |

## The character is a file

`personas/dajung.json` holds everything that makes the character: bio, world
facts, speaking rules, the 40-chapter map of the book, and a fact list gated for
both the reader and the character. `personas/miso.json` is a second, smaller
example (one JSON, another novel's character, no chapter map) — the author
story is: **write the character once, give it a number**.

```json
{
  "id": "mother-death",
  "label": "what happened to your mother in July",
  "learned_in": [19],            // her own scene where she learns it
  "revealed_in": [18, 19, 21, 22, 39],  // chapters that reveal it to the reader
  "phrases": ["she died", "the funeral", "the urn", "장례"],
  "deflection": "My mother? ... No. I'm not doing that on the phone."
}
```

A fact is blocked unless **a revealing chapter has been read** *and* **she has
lived it at the scene the reader is in**. That second clock is what keeps a
backward reader from hearing July 15 on July 6.

## Reading directions

| Direction | Reader's progress | Chapters read | Her moment |
|---|---|---|---|
| forward (1 → 40) | chapter 12 | 1–12 | the highest Da-jung scene ≤ 12 (ch. 11, June 16) |
| backward (40 → 1) | chapter 12 | 12–40 | the lowest Da-jung scene ≥ 12 (ch. 13, July 6) |

`app/reading.py` owns this; `ReadingPosition` is pure and the guard, prompt,
tools and storage all use it. Facing chapters (n and 41−n) happen in the same
week, which is why both directions stay coherent.

## Project layout

```
app/
  main.py      FastAPI: /webcall, /token, /voice, /voice/webrtc, WS /ws and /media
  media.py     Media Streams bridge: mu-law in/out, endpointing, barge-in, marks
  speech.py    SpeechPipeline: StubSpeech / FreeSpeech (Gemini + edge-tts) / OpenAISpeech
  audio.py     mu-law codec, RMS, resampler, WAV wrapper
  token.py     Twilio access tokens (Voice grant) without extra dependencies
  engine.py    ConversationEngine: LLM tool loop, memory, spoiler guard
  relay.py     Conversation Relay transport (upgrade path)
  reading.py   reading direction, read set, character moment
  persona.py   persona loading, prompt assembly, deterministic guard
  tools.py     get_reader_state / set_progress / remember / promise_callback / send_followup_text
  llm.py       Stub / Gemini / OpenAI-compatible providers
  store.py     SQLite: readers (chapter + direction), memories, calls, callbacks
personas/      character bibles (dajung = the demo)
scripts/       offline simulator
tests/         reading, guard, tools, protocol, media, token, HTTP
docs/          architecture write-up (the optional submission item)
```

## Operational notes

- **Latency (media path)**: energy VAD cuts the utterance ~700 ms after the
  caller stops; the reply is then streamed sentence by sentence in 20 ms frames,
  so the first audible words land on the first synthesized sentence instead of
  after the whole reply. The Relay path is faster per turn but needs an upgraded
  account.
- **Barge-in**: while our audio is still queued, a real voice stops her mid-sentence
  with a `clear`. Two guards keep a speaker's own echo from doing it: the energy
  floor (1500) sits above the measured leak of her voice back into the microphone
  (RMS 618) and below a real voice (RMS 3621), and a barge-in also has to hold
  its own threshold for 3 frames (60 ms) after the first 400 ms of playback.
- **Sentence streaming**: a reply is synthesized and sent one sentence at a time,
  so the first words leave while the rest is still being made, and a barge-in
  stops the sentences that have not been made yet.
- **Live readout**: `/demo/live/{identity}` returns what the call is doing
  (listening / thinking / speaking), the last thing heard and the last thing said;
  `/webcall` polls it once a second and shows it under the call button.
- **Marks**: every reply ends with a `mark`; the returned mark tells the session
  playback finished.
- **Caller identity**: a browser caller is stored as `client:<identity>`, so the
  same browser gets its memory back on the next call. Callbacks to a browser
  caller are marked `skipped_web` (there is no number to ring).
- **Cost**: list price for the media path is Media Streams $0.0044/min plus
  carrier minutes; a three-minute demo call is a few cents. Conversation Relay,
  if enabled, is $0.07/min.

## License

MIT — see `LICENSE`.
