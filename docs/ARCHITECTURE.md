## Architecture

### Call paths

Two transports sit in front of one engine, so persona, tools, memory and the
spoiler guard behave identically whether the audio comes from a browser or a
phone.

```
A) WebRTC demo path (default; works on a trial account)

 browser (Twilio Voice JS SDK)
    │  GET /token → Voice access token (VoiceGrant → TwiML App, incoming off)
    │  Twilio.Device.register() / connect({direction, chapter})
    ▼
 Twilio Programmable Voice ──POST /voice/webrtc──▶ app/main.py:voice_webrtc
    │                                               TwiML <Connect><Stream>
    │  wss://<host>/media  (8 kHz mu-law, base64, 20 ms frames)
    ▼
 app/media.py:MediaStreamSession
    ├─ start   → customParameters (caller, direction, chapter) → engine.set_position
    ├─ media   → VAD → utterance → speech.transcribe → engine.respond → TTS → media frames
    ├─ mark    → playback finished
    └─ stop    → close call row
    │
    ├─▶ app/speech.py  StubSpeech | FreeSpeech (Gemini + edge-tts) | OpenAISpeech
    ├─▶ app/engine.py  ConversationEngine (LLM tool loop → spoiler guard)
    ├─▶ app/tools.py → app/store.py (readers, memories, calls, callbacks)
    └─▶ Twilio REST: outbound callback call, follow-up SMS

B) Conversation Relay path (VOICE_MODE=relay; needs an upgraded account)

 POST /voice → TwiML <Connect><ConversationRelay url="wss://<host>/ws"
                       welcomeGreeting=… voice=… transcriptionLanguage="multi">
                  </ConversationRelay></Connect>
 wss://<host>/ws → app/relay.py:RelaySession → same ConversationEngine
```

Both paths are driven by `ConversationEngine`, which owns the reader row, the
memory list, the LLM history, the tool loop and the guard. A transport only
moves bytes or text.

### Browser access token

```
GET /token?identity=web-ab12cd  →  {token, identity, expires_at, ttl}
```

- JWT HS256, `cty: twilio-fpa;v=1`, signed with an API Key secret (or the
  Account Auth Token, in which case `iss` is the Account SID).
- `grants.voice.outgoing.application_sid` = the TwiML App whose Voice URL is
  `/voice/webrtc`. `incoming.allow = false`, so a public demo token cannot ring
  arbitrary numbers.
- TTL is one hour by default; the page re-fetches on reload.
- When the deployment is missing the WebRTC settings the endpoint answers 503
  with the exact variable names, so a judge-facing page can say what is wrong
  instead of failing silently.

### Media Streams messages used

| Direction | Event | Handling |
|---|---|---|
| in | `connected` | protocol hello; ignored |
| in | `start` | `streamSid`, `callSid`, `customParameters` → position + greeting |
| in | `media` | base64 mu-law frame → VAD buffer |
| in | `mark` | our reply finished playing |
| in | `stop` / `dtmf` | close the call / log the digit |
| out | `media` | `{streamSid, media:{payload}}`, 20 ms mu-law frames |
| out | `mark` | `reply-N`, sent after each reply |
| out | `clear` | barge-in: drop the queued audio |

Endpointing: a frame is voiced when its RMS is at or above
`MEDIA_ENERGY_THRESHOLD`; an utterance needs `MEDIA_MIN_SPEECH_MS` of speech,
ends after `MEDIA_SILENCE_MS` of silence (or `MEDIA_MAX_UTTERANCE_MS`), and
carries 300 ms of pre-roll.

### State model

| Table | Purpose |
|---|---|
| `readers` | phone or `client:<identity>` → name, `progress_chapter`, `reading_direction`, relationship, call count |
| `memories` | one short fact per row, written by the `remember` tool |
| `calls` | call log with turn count (the author's dashboard) |
| `callbacks` | due timestamps for outbound calls the character promised |

`readers.reading_direction` is added by an in-place migration when an older
database is opened. `data/hotline.sqlite3` is the whole product state; moving to
Postgres is a swap inside `app/store.py`.

### The two clocks

A palindrome novel makes "where is the reader" a two-part question.

1. **Reader's clock** — which chapters they have read. Forward at chapter N:
   1…N. Backward at chapter N: N…40.
2. **Character's clock** — her own scenes are dated and ordered; the last scene
   of hers the reader has seen is her "now". Forward: highest her-side chapter
   ≤ N. Backward: lowest her-side chapter ≥ N (and before any of her scenes,
   she is the Da-jung of the day before the box).

| Direction | They are at | Read | Her moment |
|---|---|---|---|
| forward | ch. 12 | 1–12 | ch. 11 (June 16) |
| backward | ch. 12 | 12–40 | ch. 13 (July 6) |
| backward | ch. 40 | 40 | none — before ch. 1 |

`app/reading.py` is pure: `ReadingPosition.is_read()`, `read_chapters()`,
`character_moment()`. Nothing else re-implements the rule.

### Guardrails

1. **Spoiler guard (deterministic).** Before a single token or frame leaves the
   process, the reply is matched against the persona's fact list. A fact is
   blocked unless *a chapter that reveals it has been read* **and** *she has
   lived it at her moment*. A blocked reply is replaced with the character's
   in-character deflection. This is what stops a backward reader at chapter 12
   from hearing July 15 on July 6, even though chapter 39 is already behind them.
2. **Future chapters.** A reply that names a chapter the reader has not reached
   is replaced too (`future-chapter:30` in the log).
3. **Staying in character.** Style rules in the prompt, a hard prohibition on
   mentioning AI or the book, and a meta fact that deflects "the author" and
   "the novel".
4. **Webhook signatures.** `X-Twilio-Signature` is verified on `/voice` and
   `/voice/webrtc`. Media Streams WebSocket connections carry no Twilio
   signature, so `MEDIA_WS_SECRET` appends a shared secret to the stream URL
   and the socket refuses a mismatch.
5. **Token scope.** Browser tokens can only open a call to our TwiML App.

### Latency budget (media path)

| Stage | Budget |
|---|---|
| caller stops → endpoint fires | 0.7 s (`MEDIA_SILENCE_MS`) |
| STT | 0.3–0.8 s |
| LLM first token | 0.3–0.8 s (Gemini flash / GPT-4o-mini) |
| guard + first TTS frames | 0.3–0.6 s |
| **perceived response** | **≈ 1.2–1.8 s** |

The Relay path saves the STT/TTS round trips (Twilio owns them) but is not
available on trial. Next step on the media path is sentence-level streaming so
the first clause is spoken while the rest synthesizes.

### Deployment

`render.yaml` runs `uvicorn app.main:app --host 0.0.0.0 --port $PORT` with a
persistent disk for the SQLite file. Any host that supports WebSockets works
(Fly.io, Railway, a small VPS). ngrok is fine for development; it is not stable
enough for the judging window.

### Trial account constraints (important for judging)

| Fact | Consequence |
|---|---|
| Conversation Relay is not in the trial allowance | `VOICE_MODE=media` is the default; Relay is opt-in |
| Trial ends ~2027-01-08 (30 days from 2026-12-09) | The demo also stops working then, before judging (02-04…02-16) |
| 75 voice minutes total | Rehearse with `SPEECH_PROVIDER=stub`; spend real minutes on final takes only |
| Speech (STT/TTS) would be the real cost | `SPEECH_PROVIDER=free` keeps it at $0: Gemini's free tier listens, Edge neural voices speak |
| Buying a number needs an upgrade | The browser path needs no number at all |

Mitigation: a fresh trial account created close to the deadline (email + SMS
only, no card, no ID), re-pointed at the same TwiML App, covers the judging
window; the 3-minute video and the repository carry the submission regardless.
