## Architecture

### Call path

```
 reader's phone
      │  dials a US local number (Twilio)
      ▼
 Twilio Programmable Voice
      │  POST https://<host>/voice   (X-Twilio-Signature)
      ▼
 app/main.py:voice  ── TwiML ──▶ <Connect><ConversationRelay url="wss://<host>/ws"
                                     welcomeGreeting=… voice=… transcriptionLanguage="multi">
                                   </ConversationRelay></Connect>
      │
      ▼
 Twilio Conversation Relay  ──▶ speech-to-text, turn detection, barge-in, TTS
      │  WebSocket JSON
      ▼
 app/relay.py:RelaySession
      ├─ setup   → load reader, memories, pending callbacks, open call row
      ├─ prompt  → LLM tool loop (≤3 rounds) → spoiler guard → text chunks
      ├─ interrupt → record what was heard
      └─ error   → log, keep the call alive
      │
      ├─▶ app/llm.py  (Stub | Gemini | OpenAI-compatible) + tool schemas
      ├─▶ app/tools.py → app/store.py (SQLite: readers, memories, calls, callbacks)
      └─▶ Twilio REST: outbound callback call, follow-up SMS
```

### Conversation Relay messages used

| Direction | Type | Handling |
|---|---|---|
| in | `setup` | `callSid`, caller number, `customParameters` → session start |
| in | `prompt` (`last:true`) | one user turn; partial prompts are ignored until the turn ends |
| in | `interrupt` | `utteranceUntilInterrupt` recorded on the assistant turn |
| in | `dtmf`, `error` | logged; errors never end the call |
| out | `text` | `{token, last, interruptible:true}`, ~90 chars per chunk |
| out | `end` | only on unrecoverable failure |

### State model

| Table | Purpose |
|---|---|
| `readers` | phone → name, `progress_chapter`, relationship, return call count |
| `memories` | one short fact per row, written by the `remember` tool |
| `calls` | call log with turn count (the author's dashboard) |
| `callbacks` | due timestamps for outbound calls the character promised |

The SQLite file is the whole product state. Moving to Postgres or Twilio
Conversation Memory later is a swap inside `app/store.py`.

### Guardrails

1. **Spoiler guard (deterministic).** Prompt tells the model where the reader is;
   `apply_spoiler_guard()` independently rewrites any reply that names a future
   event before `reveal_after_chapter`, using the persona's in-character
   deflection. The reader is protected even when the model slips.
2. **Staying in character.** Style rules in the system prompt, plus a hard
   prohibition on mentioning AI; the persona file owns the voice.
3. **Signature validation.** `X-Twilio-Signature` is verified on the Voice
   webhook and on the WebSocket handshake; an invalid signature is refused.

### Latency budget (target)

| Stage | Budget |
|---|---|
| caller stops speaking → `prompt(last)` | 0.3–0.6 s (Relay turn detection) |
| LLM first token | 0.3–0.8 s (Gemini flash) |
| guard + first `text` chunk | < 0.05 s |
| **perceived response** | **≈ 1 s** |

Next implementation step: convert `LLM.reply()` into an async token stream so
the first chunk is spoken as the model generates it.

### Deployment

`render.yaml` runs `uvicorn app.main:app --host 0.0.0.0 --port $PORT` with a
persistent disk for the SQLite file. Any host that supports WebSockets works
(Fly.io, Railway, a small VPS). ngrok is fine for development; it is not stable
enough for the judging window.
