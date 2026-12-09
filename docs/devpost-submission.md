# Devpost submission — draft copy (English)

Everything here is a draft the author can edit before the January deadline.

## Project name

Character Hotline

## Elevator line (tagline, 140 chars)

A novel's character answers when you call — she knows how far you've read, in either direction, and she never spoils it.

## Inspiration

I published my first novel this year. The strangest part of finishing it was the silence afterwards: readers finish the last page and there is nowhere for the conversation to go. Email lists are one-way, signings are rare, and a book cannot pick up the phone.

My novel is also a palindrome. It has forty chapters and can be read from either end. Read it from chapter 1 and Da-jung in Seoul walks forward while Hannah in New York walks backward; start at 40 and it is the other way round. That structure is what made a voice character interesting: not just "who is the reader talking to", but *from when* is the character speaking.

So we gave Da-jung a line.

## What it does

Open the demo link, pick the end you started from and the chapter you are on, and press Call. Da-jung answers in the browser — a real Twilio call, not a recording.

- **She knows where you are.** Tell her the chapter and she speaks only from that point. She also knows which end you started from, because it changes her own past: at chapter 12 reading forward she is in April; at chapter 12 reading backward she is in July.
- **She never spoils it.** Ask how it ends and she answers the way a person would — she has not lived it yet. The guard is code, not an instruction: any reply that touches a fact the reader has not reached is replaced before a single audio frame is sent.
- **She remembers you.** Your name, why you called, what you said about your own mother — stored and brought up next time: "You called before. I remember."
- **She calls you back.** Ask her to ring when you have read further and a real outbound call arrives at that time (PSTN number), or the promise waits in the author dashboard.
- **She texts you after.** A link to what you talked about, from the same number.

Under the hood the character is a single JSON file: bio, world facts, speaking rules, the 40-chapter map, and a fact list gated for both the reader and the character. Any author can write that file and give their character a phone line.

## How we built it

- **Twilio Client (Voice JS SDK) over WebRTC.** The page fetches a short-lived Access Token from `/token` (JWT, HS256, `VoiceGrant` scoped to one TwiML App, incoming disabled) and registers `Twilio.Device`. Pressing Call connects through the TwiML App to our backend. This path needs no phone number and runs on a trial account.
- **`<Connect><Stream>` (Media Streams) for the audio.** Twilio sends 8 kHz mu-law both ways in 20 ms frames. Our bridge does energy-based endpointing (pre-roll, minimum speech, trailing silence), transcribes, runs the conversation, synthesizes, and streams frames back — with a `mark` after each reply and a `clear` when the caller barges in mid-sentence.
- **Conversation Relay** is kept behind `VOICE_MODE=relay` as the low-latency upgrade path (Twilio does STT, turn detection and TTS). Both transports drive the same conversation engine.
- **FastAPI + WebSockets** for the token endpoint, webhooks, the Media Streams socket and the agent-facing dashboard.
- **LLM with tools** (Gemini by default, OpenAI-compatible optional). Five tools fire mid-call: `get_reader_state`, `set_progress` (chapter **and** reading direction), `remember`, `promise_callback`, `send_followup_text`.
- **SQLite** stores readers (chapter + direction), memories, calls and scheduled callbacks; the callback worker uses the Twilio REST API, and follow-ups go out as SMS.
- **A deterministic spoiler guard on two clocks.** A fact may be spoken only if (a) a chapter that reveals it has been read, *and* (b) the character has lived it at the scene the reader is in. The second clock is what keeps a backward reader from hearing July 15 on July 6, even though chapter 39 is already behind them.
- Webhook signatures are verified on both voice webhooks; the Media Streams socket takes a shared-secret URL parameter.
- 54 tests cover the reading model, the guard, the tools, the Media Streams path, the token and the HTTP surface — all offline, with a stub model and a stub speech provider.

## Challenges

- **A palindrome makes "progress" two-dimensional.** A single chapter number is not enough: the same chapter means a different date depending on the end you started from. We ended up with a small reading model (read set + character moment) that everything else — prompt, tools, guard, dashboard — consumes.
- **Spoilers are unforgivable in a fiction product.** A prompt is not a guarantee, so the guard is code that rewrites the reply.
- **The trial account has no Conversation Relay.** Rather than pay for an upgrade, we built the Media Streams bridge ourselves — which turned out to be the more interesting engineering story, and the reason judges can try it from a browser with nothing installed.
- **Latency is the experience.** Replies are capped near 35 words and spoken one sentence at a time — the first audio frame leaves as soon as that sentence synthesizes, not after the whole reply — and endpointing waits out 700 ms of silence while the energy floor stays above a phone speaker's echo.

## Accomplishments we are proud of

The moment the same question gets two different answers. "What are you doing today?" at chapter 12 — April, "I'm at work, it's a Tuesday" — and then, switching to backward, at the same chapter: July, "I'm in New York. I just came back from the nursing home." Same number, same voice, a different woman, because the reader turned the book around.

And the second call that opens with "You called before, didn't you. I remember."

## What we learned

Voice changes what a story can do. Text asks the reader to imagine a voice; a phone call gives them one, and then the character can ask a question the book never could. Structure can be a product feature too: a two-way novel becomes a two-way conversation.

## What's next

An author-facing builder: upload a character bible, get a line, see the calls readers made. Then chapter-aware callbacks ("call me when you finish chapter 18"), a dashboard of the questions readers ask most — which is also a writing tool — and a Korean/English switch by default for diaspora stories.

## Built with

`twilio-voice`, `twilio-voice-sdk`, `twilio-media-streams`, `twilio-rest-api`, `webrtc`, `fastapi`, `python`, `websockets`, `sqlite`, `gemini`, `openai`

## Tags

Voice AI, Media Streams, WebRTC, Interactive Fiction, Publishing, Conversational AI

## Demo video script (under 3 minutes, English)

| Time | Shot | Line |
|---|---|---|
| 0:00-0:14 | `/webcall`: pick "from the front", chapter 5, press Call | Da-jung: "Hello? ... Yes, this is Da-jung." |
| 0:14-0:40 | Live call | Caller: "I'm at chapter five." She answers from April, not November. |
| 0:40-1:00 | Live call, caller interrupts | She stops mid-sentence; the queued audio is cleared and she listens. |
| 1:00-1:20 | Live call | "How does it end?" — she deflects in character. Cut to the server log: `spoiler guard fired`. |
| 1:20-1:40 | Second call | "You called before. I remember." She brings up what the caller said last time. |
| 1:40-2:00 | Same chapter, other direction | Backward at chapter 12: same question, a different woman, a different month. |
| 2:00-2:25 | Architecture card | Voice JS SDK → TwiML App → Media Streams → engine/guard → SQLite |
| 2:25-2:45 | Author view | One JSON per character; the call log and reader positions |
| 2:45-3:00 | Card | "For the author, a line to readers. For the reader, the story after the story." |

## Fields to paste into Devpost

- **Try it (link for judges):** `https://<host>/webcall` — no login, no install; press Call
- **Repository:** (to fill once the public repo exists)
- **Video:** (to fill once uploaded)
- **Track:** Track 2: The Voice-First NPC
