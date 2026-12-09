"""Character Hotline — FastAPI entrypoint.

Endpoints
    GET  /healthz            liveness + configuration probe
    GET  /                   redirect to /webcall
    GET  /webcall            browser phone (Twilio Voice JS SDK over WebRTC)
    GET  /token              short-lived Voice access token for the browser
    POST /voice              Voice webhook for a phone number -> TwiML
    POST /voice/webrtc       TwiML App Voice URL for browser calls -> TwiML
    POST /voice/action       Connect action callback (call ended / failed)
    WS   /ws                 Conversation Relay channel (upgraded accounts)
    WS   /media              Media Streams channel (default; works on trial)
    POST /calls/outbound     start an outbound PSTN call
    GET  /demo               small author dashboard (calls, reader positions)
    GET  /demo/reader/{id}   JSON state for one reader
    GET  /demo/live/{id}     what the call is doing right now (page polls it)

Two voice transports, one engine:
  * media (default) — browser/phone audio is mu-law over Media Streams and we
    do STT/TTS ourselves. This is the path that runs on a trial account.
  * relay — Twilio Conversation Relay does STT/turn-taking/TTS. Needs an
    upgraded account; kept as the low-latency upgrade path.

Run locally:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
from contextlib import asynccontextmanager
from typing import Any
from xml.sax.saxutils import escape, quoteattr

import httpx
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response

from .config import settings
from .engine import ConversationEngine
from .llm import build_llm
from .media import MediaStreamSession, parse_client_params
from .persona import Persona, load_persona
from .reading import normalize_direction
from .relay import RelaySession
from .speech import build_speech
from .store import Store
from .token import create_access_token, new_identity
from .tools import TOOL_SCHEMAS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("hotline")

PERSONA: Persona = load_persona(settings.persona_path)
STORE = Store(settings.database_path)
LLM = build_llm(settings, TOOL_SCHEMAS)
SPEECH = build_speech(settings)

TWILIO_API = "https://api.twilio.com/2010-04-01"
SDK_URL = "https://cdn.jsdelivr.net/npm/@twilio/voice-sdk@2/dist/twilio.min.js"


class LiveRegistry:
    """The last thing each call heard and said, kept in memory for /demo/live.

    A browser call has no other feedback: if the microphone is muted or the
    transcriber hears nothing, the page would show a connected call with no
    voice and no explanation. This is the smallest thing that fixes that, and
    it holds no audio and nothing about other callers.
    """

    def __init__(self, limit: int = 200) -> None:
        self._items: dict[str, dict[str, Any]] = {}
        self._limit = limit

    def update(self, identity: str, state: dict[str, Any]) -> None:
        self._items[identity] = state
        while len(self._items) > self._limit:
            self._items.pop(next(iter(self._items)), None)

    def get(self, identity: str) -> dict[str, Any] | None:
        return self._items.get(identity)


LIVE = LiveRegistry()


# ---------------------------------------------------------------------------
# Twilio REST helpers
# ---------------------------------------------------------------------------
def _twilio_auth() -> tuple[str, str]:
    return settings.twilio_account_sid, settings.twilio_auth_token


async def send_sms(to: str, body: str) -> bool:
    if not settings.twilio_ready() or to.startswith("client:"):
        logger.info("SMS skipped (not a phone number): to=%s", to)
        return False
    url = f"{TWILIO_API}/Accounts/{settings.twilio_account_sid}/Messages.json"
    data = {"To": to, "From": settings.twilio_from_number, "Body": body}
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(url, data=data, auth=_twilio_auth())
    if response.status_code >= 300:
        logger.warning("SMS failed %s: %s", response.status_code, response.text[:300])
        return False
    return True


async def place_call(to: str, character: str | None = None) -> dict[str, Any]:
    """Place a real outbound call that connects to the same engine."""
    if not settings.twilio_ready():
        return {"ok": False, "error": "twilio not configured"}
    if to.startswith("client:"):
        return {"ok": False, "error": "browser callers cannot be dialled back"}
    url = f"{TWILIO_API}/Accounts/{settings.twilio_account_sid}/Calls.json"
    character = character or PERSONA.id
    data = {
        "To": to,
        "From": settings.twilio_from_number,
        "Url": f"{settings.http_base}/voice?character={character}",
        "Method": "POST",
        "Timeout": "25",
    }
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.post(url, data=data, auth=_twilio_auth())
    ok = response.status_code < 300
    payload = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
    if not ok:
        logger.warning("call failed %s: %s", response.status_code, response.text[:300])
    return {"ok": ok, "sid": payload.get("sid"), "to": to, "status": payload.get("status")}


# ---------------------------------------------------------------------------
# Signature validation
# ---------------------------------------------------------------------------
def twilio_signature(url: str, params: dict[str, str], token: str) -> str:
    payload = url + "".join(f"{key}{params[key]}" for key in sorted(params))
    digest = hmac.new(token.encode(), payload.encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def valid_signature(
    url: str,
    params: dict[str, str],
    signature: str | None,
    token: str | None = None,
) -> bool:
    if not settings.validate_signature:
        return True
    token = token if token is not None else settings.twilio_auth_token
    if not token:
        # Without a token there is nothing to verify against; the deployment
        # sets TWILIO_AUTH_TOKEN, so this only happens in local runs.
        logger.warning("signature check skipped: no auth token configured")
        return True
    if not signature:
        return False
    return hmac.compare_digest(twilio_signature(url, params, token), signature)


# ---------------------------------------------------------------------------
# TwiML builders
# ---------------------------------------------------------------------------
def media_stream_url() -> str:
    url = f"{settings.websocket_base}/media"
    if settings.media_ws_secret:
        url += f"?secret={settings.media_ws_secret}"
    return url


def media_twiml(params: dict[str, str], stream_url: str | None = None, action_url: str | None = None) -> str:
    """<Connect><Stream> — bidirectional audio over Media Streams."""
    stream_url = stream_url or media_stream_url()
    action = f' action={quoteattr(action_url)}' if action_url else ""
    children = "".join(
        f'\n      <Parameter name={quoteattr(str(key))} value={quoteattr(str(value))}/>'
        for key, value in params.items()
        if value not in (None, "")
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect{action}>
    <Stream url={quoteattr(stream_url)}>{children}
    </Stream>
  </Connect>
</Response>"""


def relay_twiml(
    persona: Persona,
    greeting: str,
    ws_url: str | None = None,
    action_url: str | None = None,
    params: dict[str, str] | None = None,
) -> str:
    """<Connect><ConversationRelay> — Twilio does STT/turns/TTS."""
    ws_url = ws_url or f"{settings.websocket_base}/ws"
    action = f' action={quoteattr(action_url)}' if action_url else ""
    children = "".join(
        f'\n      <Parameter name={quoteattr(str(key))} value={quoteattr(str(value))}/>'
        for key, value in (params or {"character": persona.id}).items()
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect{action}>
    <ConversationRelay url={quoteattr(ws_url)}
        welcomeGreeting={quoteattr(greeting)}
        voice={quoteattr(persona.voice)}
        ttsLanguage={quoteattr(persona.tts_language)}
        transcriptionLanguage={quoteattr(persona.transcription_language)}
        interruptible="true"
        dtmfDetection="true"
        speechTimeout="auto"
        applicationReconnect="true">{children}
    </ConversationRelay>
  </Connect>
</Response>"""


def build_twiml(form: dict[str, str], caller: str) -> str:
    """Pick the transport and assemble the TwiML for one inbound call."""
    reader = STORE.get_or_create_reader(caller)
    greeting = PERSONA.greeting_for(reader)
    action_url = f"{settings.http_base}/voice/action"

    params: dict[str, str] = {"character": form.get("character") or PERSONA.id}
    params["caller"] = caller
    direction = form.get("direction")
    chapter = form.get("chapter") or form.get("Chapter")
    if direction:
        params["direction"] = normalize_direction(direction)
    if chapter and str(chapter).isdigit():
        params["chapter"] = str(int(chapter))

    if settings.voice_mode == "relay":
        return relay_twiml(PERSONA, greeting, action_url=action_url, params=params)
    return media_twiml(params, action_url=action_url)


# ---------------------------------------------------------------------------
# Background callback worker
# ---------------------------------------------------------------------------
async def callback_worker() -> None:
    """Fires the outbound calls the character promised during a call."""
    while True:
        try:
            for item in STORE.due_callbacks():
                if item["phone"].startswith("client:"):
                    # A browser demo caller has no number to ring; the promise
                    # stays visible in the dashboard instead of failing.
                    STORE.mark_callback(item["id"], "skipped_web")
                    logger.info("callback %s skipped (web caller)", item["id"])
                    continue
                result = await place_call(item["phone"])
                STORE.mark_callback(item["id"], "sent" if result.get("ok") else "failed")
                logger.info("callback %s -> %s (%s)", item["id"], item["phone"], result)
        except Exception:  # keep the worker alive through transient failures
            logger.exception("callback worker error")
        await asyncio.sleep(max(5, settings.callback_poll_seconds))


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(callback_worker())
    logger.info(
        "Character Hotline up. persona=%s mode=%s llm=%s speech=%s webrtc=%s host=%s",
        PERSONA.id,
        settings.voice_mode,
        settings.llm_provider,
        getattr(SPEECH, "name", "?"),
        settings.webrtc_ready(),
        settings.public_host,
    )
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Character Hotline", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Voice webhooks
# ---------------------------------------------------------------------------
@app.post("/voice")
async def voice(request: Request) -> Response:
    form = dict(await request.form())
    signature = request.headers.get("X-Twilio-Signature")
    if not valid_signature(str(request.url), form, signature):
        return PlainTextResponse("invalid signature", status_code=403)

    caller = normalize_phone(form.get("From"))
    twiml = build_twiml({k: str(v) for k, v in form.items()}, caller)
    logger.info("voice webhook from %s mode=%s", caller, settings.voice_mode)
    return Response(content=twiml, media_type="application/xml")


@app.post("/voice/webrtc")
async def voice_webrtc(request: Request) -> Response:
    """TwiML App Voice URL for calls started from the browser (Voice JS SDK)."""
    form = dict(await request.form())
    signature = request.headers.get("X-Twilio-Signature")
    if not valid_signature(str(request.url), form, signature):
        return PlainTextResponse("invalid signature", status_code=403)

    caller = normalize_phone(form.get("From"))
    twiml = build_twiml({k: str(v) for k, v in form.items()}, caller)
    logger.info(
        "webrtc call from %s direction=%s chapter=%s",
        caller,
        form.get("direction"),
        form.get("chapter"),
    )
    return Response(content=twiml, media_type="application/xml")


@app.post("/voice/action")
async def voice_action(request: Request) -> Response:
    form = dict(await request.form())
    logger.info("call action: %s", form.get("CallStatus"))
    return Response(content="ok", media_type="text/plain")


# ---------------------------------------------------------------------------
# Access token for the browser
# ---------------------------------------------------------------------------
def token_payload(identity: str, ttl: int | None = None) -> dict[str, Any]:
    secret = settings.twilio_api_key_secret or settings.twilio_auth_token
    token = create_access_token(
        account_sid=settings.twilio_account_sid,
        identity=identity,
        app_sid=settings.twilio_twiml_app_sid,
        api_key_sid=settings.twilio_api_key_sid,
        secret=secret,
        ttl=ttl or settings.token_ttl_seconds,
    )
    return token.to_dict()


@app.get("/token")
@app.post("/token")
async def token(request: Request) -> JSONResponse:
    raw = request.query_params.get("identity") or ""
    if request.method == "POST":
        try:
            body = await request.json()
            raw = body.get("identity") or raw
        except Exception:
            form = await request.form()
            raw = form.get("identity") or raw
    identity = "".join(ch for ch in raw if ch.isalnum() or ch in "-_")[:32] or new_identity()

    if not settings.webrtc_ready():
        return JSONResponse(
            {
                "ok": False,
                "error": "webrtc_not_configured",
                "identity": identity,
                "need": ["TWILIO_ACCOUNT_SID", "TWILIO_TWIML_APP_SID", "TWILIO_API_KEY_SID/SECRET"],
            },
            status_code=503,
        )
    payload = token_payload(identity)
    return JSONResponse({"ok": True, **payload, "voice_mode": settings.voice_mode})


# ---------------------------------------------------------------------------
# Realtime channels
# ---------------------------------------------------------------------------
@app.websocket("/ws")
async def relay_socket(websocket: WebSocket) -> None:
    signature = websocket.headers.get("X-Twilio-Signature")
    url = f"{settings.websocket_base}/ws"
    if not valid_signature(url, {}, signature):
        await websocket.close(code=1008)
        return

    await websocket.accept()
    call_sid = None
    session: RelaySession | None = None

    async def send(payload: dict[str, Any]) -> None:
        await websocket.send_json(payload)

    try:
        while True:
            data = await websocket.receive_json()
            if session is None and data.get("type") == "setup":
                call_sid = data.get("callSid")
                session = RelaySession(
                    send=send,
                    store=STORE,
                    persona=PERSONA,
                    llm=LLM,
                    settings=settings,
                    phone=normalize_phone(data.get("from")),
                    call_sid=call_sid,
                    sms_sender=send_sms,
                )
            if session is None:
                continue
            await session.on_message(data)
    except WebSocketDisconnect:
        logger.info("call %s disconnected", call_sid)
    except Exception:
        logger.exception("relay session failed")
        if session is not None:
            try:
                await session.say("Give me a second - the line dropped. Call me back in a minute.")
                await websocket.send_json({"type": "end"})
            except Exception:
                pass
    finally:
        if session is not None:
            await session.close(summary=f"{session.turns} turns")


@app.websocket("/media")
async def media_socket(websocket: WebSocket) -> None:
    """Media Streams: raw mu-law audio in, raw mu-law audio out."""
    if settings.media_ws_secret:
        if websocket.query_params.get("secret") != settings.media_ws_secret:
            await websocket.close(code=1008)
            return

    await websocket.accept()
    session: MediaStreamSession | None = None
    phone = "unknown"
    call_sid = None

    async def send(payload: dict[str, Any]) -> None:
        await websocket.send_json(payload)

    try:
        while True:
            try:
                message = await asyncio.wait_for(
                    websocket.receive_json(),
                    timeout=max(5, settings.media_idle_timeout_s),
                )
            except asyncio.TimeoutError:
                # A live stream sends a frame every 20 ms. This long without one
                # means the call is gone even though no `stop` arrived, so the
                # call row is closed here instead of staying open forever.
                logger.info(
                    "media stream %s silent for %ss; closing the call",
                    call_sid or phone,
                    settings.media_idle_timeout_s,
                )
                break
            event = message.get("event")
            if session is None:
                if event != "start":
                    continue
                start = message.get("start") or {}
                params = parse_client_params(start.get("customParameters") or {})
                call_sid = start.get("callSid")
                phone = normalize_phone(
                    params.get("caller") or (start.get("customParameters") or {}).get("caller")
                )
                engine = ConversationEngine(
                    store=STORE,
                    persona=PERSONA,
                    llm=LLM,
                    settings=settings,
                    phone=phone,
                    call_sid=call_sid,
                    sms_sender=send_sms,
                )
                session = MediaStreamSession(
                    send=send,
                    engine=engine,
                    speech=SPEECH,
                    settings=settings,
                    phone=phone,
                    call_sid=call_sid,
                    params=params,
                    on_state=lambda state, who=phone: LIVE.update(who, state),
                )
            await session.on_message(message)
    except WebSocketDisconnect:
        logger.info("media stream %s disconnected", call_sid)
    except Exception:
        logger.exception("media stream failed")
    finally:
        if session is not None:
            try:
                await session.close()
            except Exception:
                # Whatever happened to the socket, the call row must be closed.
                logger.exception("closing media session %s failed", call_sid)
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Outbound trigger (judge access / demo)
# ---------------------------------------------------------------------------
@app.post("/calls/outbound")
async def outbound(request: Request, to: str | None = None) -> JSONResponse:
    if to is None:
        try:
            body = await request.json()
            to = body.get("to")
        except Exception:
            form = await request.form()
            to = form.get("to")
    if not to:
        return JSONResponse({"ok": False, "error": "missing 'to'"}, status_code=400)
    result = await place_call(normalize_phone(to))
    return JSONResponse(result)


@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "persona": PERSONA.id,
            "chapters": PERSONA.chapters_total,
            "voice_mode": settings.voice_mode,
            "llm": settings.llm_provider,
            "speech": getattr(SPEECH, "name", "?"),
            "speech_ready": settings.speech_ready(),
            "twilio_configured": settings.twilio_ready(),
            "webrtc_configured": settings.webrtc_ready(),
            "trial_safe": not settings.voice_mode == "relay",
        }
    )


# ---------------------------------------------------------------------------
# Author-facing demo dashboard
# ---------------------------------------------------------------------------
@app.get("/demo/reader/{ident}")
async def demo_reader(ident: str) -> JSONResponse:
    return JSONResponse(STORE.dump_reader(normalize_phone(ident), total=PERSONA.chapters_total))


@app.get("/demo/live/{ident}")
async def demo_live(ident: str) -> JSONResponse:
    """What this call is doing right now, for the /webcall page to poll.

    Returns a status the caller can read (listening / thinking / speaking), the
    last thing they said, the last thing the character said, and the turn count.
    No audio, no other callers, no phone numbers.
    """
    phone = ident if ident.startswith("client:") else normalize_phone(ident)
    state = LIVE.get(phone)
    if state is not None:
        return JSONResponse({"ok": True, "identity": phone, **state})
    reader = STORE.dump_reader(phone, total=PERSONA.chapters_total)
    return JSONResponse(
        {
            "ok": True,
            "identity": phone,
            "status": "idle",
            "heard": "",
            "said": "",
            "turns": 0,
            "barge_ins": 0,
            "chapter": reader["reader"]["progress_chapter"],
            "direction": reader["reader"]["reading_direction"],
            "started_at": None,
            "updated_at": None,
        }
    )


@app.get("/demo", response_class=HTMLResponse)
async def demo_home() -> str:
    calls = STORE.call_log(15)
    rows = "".join(
        f"<tr><td>{escape(str(c['phone']))}</td><td>{c['started_at'][:19]}</td>"
        f"<td>{c['turns']}</td><td>{escape(str(c.get('summary') or ''))}</td></tr>"
        for c in calls
    ) or "<tr><td colspan=4>no calls yet</td></tr>"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Character Hotline — author view</title>
<style>
 body{{font-family:ui-sans-serif,system-ui;margin:40px;max-width:900px}}
 h1{{font-size:20px}} table{{border-collapse:collapse;width:100%}}
 td,th{{border-bottom:1px solid #eee;padding:8px;text-align:left;font-size:14px}}
 code{{background:#f4f4f4;padding:2px 4px;border-radius:4px}}
</style></head>
<body>
 <h1>{escape(PERSONA.display_name)} — call log</h1>
 <p>Persona <code>{escape(PERSONA.id)}</code> · chapters {PERSONA.chapters_total} ·
    transport <code>{escape(settings.voice_mode)}</code> ·
    model <code>{escape(settings.llm_provider)}</code> ·
    speech <code>{escape(getattr(SPEECH, 'name', '?'))}</code></p>
 <table><tr><th>caller</th><th>started (UTC)</th><th>turns</th><th>summary</th></tr>{rows}</table>
</body></html>"""


# ---------------------------------------------------------------------------
# Browser phone
# ---------------------------------------------------------------------------
@app.get("/")
async def root() -> RedirectResponse:
    return RedirectResponse("/webcall")


@app.get("/webcall", response_class=HTMLResponse)
async def webcall() -> str:
    chapters = "".join(f'<option value="{n}">{n}</option>' for n in range(1, PERSONA.chapters_total + 1))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Call {escape(PERSONA.display_name)} — Character Hotline</title>
<style>
 :root {{ color-scheme: light dark; }}
 body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; margin: 0;
        background: #faf7f2; color: #1d1b18; }}
 main {{ max-width: 640px; margin: 0 auto; padding: 32px 20px 64px; }}
 h1 {{ font-size: 26px; margin: 0 0 4px; letter-spacing: -0.02em; }}
 .sub {{ color: #6b645c; margin: 0 0 28px; font-size: 15px; }}
 .card {{ background: #fff; border: 1px solid #e7e0d6; border-radius: 16px; padding: 20px;
          box-shadow: 0 1px 2px rgba(0,0,0,.04); }}
 label {{ display: block; font-size: 13px; color: #6b645c; margin: 0 0 6px; }}
 select, input {{ width: 100%; padding: 10px 12px; font-size: 15px; border-radius: 10px;
                  border: 1px solid #d9d1c5; background: #fffdf9; color: inherit; }}
 .row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 16px; }}
 .call {{ width: 100%; margin-top: 18px; padding: 14px; font-size: 16px; font-weight: 600;
          border: 0; border-radius: 12px; background: #c0392b; color: #fff; cursor: pointer; }}
 .call.end {{ background: #333; }}
 .call:disabled {{ opacity: .5; cursor: default; }}
 #status {{ margin-top: 16px; font-size: 14px; color: #6b645c; min-height: 20px; }}
 #log {{ margin-top: 18px; font-size: 13px; color: #6b645c; white-space: pre-wrap; }}
 .live {{ margin-top: 16px; border-top: 1px solid #eee7dd; padding-top: 14px; }}
 .live-status {{ display: flex; align-items: center; gap: 8px; font-size: 15px; font-weight: 600; }}
 .dot {{ width: 9px; height: 9px; border-radius: 50%; background: #bdb5aa; flex: none; }}
 .dot.listening {{ background: #2e9e5b; }}
 .dot.thinking {{ background: #d08a1c; }}
 .dot.speaking {{ background: #c0392b; }}
 .live-line {{ margin-top: 10px; font-size: 13.5px; }}
 .live-tag {{ display: block; color: #8a8279; font-size: 11.5px; letter-spacing: .02em;
              text-transform: uppercase; margin-bottom: 2px; }}
 .live-line div {{ color: #1d1b18; line-height: 1.45; word-break: break-word; }}
 .live-line div.empty {{ color: #a9a199; }}
 .note {{ font-size: 12.5px; color: #8a8279; margin-top: 18px; line-height: 1.6; }}
</style></head>
<body><main>
 <h1>Call {escape(PERSONA.display_name)}</h1>
 <p class="sub">A character from “{escape(str(PERSONA.book.get('title', '')))}”. She knows how far you have read.</p>
 <div class="card">
   <div class="row">
     <div>
       <label for="direction">Reading from</label>
       <select id="direction">
         <option value="forward">the front (1 → {PERSONA.chapters_total})</option>
         <option value="backward">the back ({PERSONA.chapters_total} → 1)</option>
       </select>
     </div>
     <div>
       <label for="chapter">Chapter you are at</label>
       <select id="chapter"><option value="">not started</option>{chapters}</select>
     </div>
   </div>
   <button class="call" id="call" type="button">Call</button>
   <div id="status">Ready.</div>
   <div id="live" class="live" hidden>
     <div class="live-status"><span class="dot" id="live-dot"></span><span id="live-status">Waiting for the line…</span></div>
     <div class="live-line">
       <span class="live-tag">내가 한 말 · You said</span>
       <div id="live-heard" class="empty">—</div>
     </div>
     <div class="live-line">
       <span class="live-tag">다정이 말 · Da-jung said</span>
       <div id="live-said" class="empty">—</div>
     </div>
   </div>
   <div id="log"></div>
 </div>
 <p class="note">Your microphone audio goes to Twilio and is transcribed to answer you.
   Nothing is recorded by this page, and the readout below only shows the last
   thing heard and said on this call. Use headphones to avoid echo.</p>
</main>
<script src="{SDK_URL}"></script>
<script>
const statusEl = document.getElementById('status');
const logEl = document.getElementById('log');
const callBtn = document.getElementById('call');
const liveEl = document.getElementById('live');
const liveStatusEl = document.getElementById('live-status');
const liveDotEl = document.getElementById('live-dot');
const liveHeardEl = document.getElementById('live-heard');
const liveSaidEl = document.getElementById('live-said');
let device = null, call = null, pollTimer = null;

// What the server says the call is doing right now. The page asks once a second,
// so a muted microphone or a missed word is visible instead of silent.
const LIVE_LABELS = {{
  idle: 'Waiting for the line… · 연결 대기',
  listening: '지금 듣고 있어요 · Listening',
  thinking: '다정이 생각 중… · Thinking',
  speaking: '다정이 답변 중 · Speaking',
  ended: '통화가 끝났어요 · Call ended',
}};

function liveIdentity() {{
  return 'client:' + identity();
}}

function paintLive(data) {{
  const state = (data && data.status) || 'idle';
  liveStatusEl.textContent = LIVE_LABELS[state] || LIVE_LABELS.idle;
  liveDotEl.className = 'dot ' + (state === 'ended' ? '' : state);
  const heard = (data && data.heard) || '';
  const said = (data && data.said) || '';
  liveHeardEl.textContent = heard || '—';
  liveSaidEl.textContent = said || '—';
  liveHeardEl.className = heard ? '' : 'empty';
  liveSaidEl.className = said ? '' : 'empty';
}}

async function pollLive() {{
  try {{
    const res = await fetch('/demo/live/' + encodeURIComponent(liveIdentity()), {{ cache: 'no-store' }});
    if (res.ok) paintLive(await res.json());
  }} catch (e) {{ /* the line is more important than the readout */ }}
}}

function startLive() {{
  liveEl.hidden = false;
  if (pollTimer) return;
  pollLive();
  pollTimer = setInterval(pollLive, 1000);
}}

function stopLive() {{
  if (pollTimer) {{ clearInterval(pollTimer); pollTimer = null; }}
  pollLive();
}}

function log(line) {{
  logEl.textContent = (line + "\\n" + logEl.textContent).slice(0, 1200);
  console.log(line);
}}

async function getToken(identity) {{
  const res = await fetch('/token?identity=' + encodeURIComponent(identity));
  const data = await res.json();
  if (!res.ok || !data.token) {{
    throw new Error(data.error === 'webrtc_not_configured'
      ? 'Server is missing Twilio WebRTC settings (TWILIO_TWIML_APP_SID / API key).'
      : (data.error || 'token failed'));
  }}
  return data.token;
}}

function identity() {{
  let id = localStorage.getItem('hotline_identity');
  if (!id) {{
    id = 'web-' + Math.random().toString(36).slice(2, 8);
    localStorage.setItem('hotline_identity', id);
  }}
  return id;
}}

async function start() {{
  callBtn.disabled = true;
  statusEl.textContent = 'Getting a Twilio access token…';
  try {{
    const token = await getToken(identity());
    if (!device) {{
      device = new Twilio.Device(token, {{ codecPreferences: ['opus', 'pcmu'], logLevel: 1 }});
      device.on('registered', () => log('Twilio.Device registered'));
      device.on('error', (err) => {{ log('Twilio error: ' + err.message); }});
    }} else {{
      device.updateToken(token);
    }}
    await device.register();
    const params = {{
      direction: document.getElementById('direction').value,
      chapter: document.getElementById('chapter').value || '',
    }};
    statusEl.textContent = 'Calling…';
    call = await device.connect({{ params }});
    call.on('accept', () => {{ statusEl.textContent = 'Connected — say hello.'; callBtn.textContent = 'Hang up'; callBtn.classList.add('end'); callBtn.disabled = false; liveEl.hidden = false; startLive(); }});
    call.on('disconnect', () => {{ statusEl.textContent = 'Call ended.'; callBtn.textContent = 'Call'; callBtn.classList.remove('end'); callBtn.disabled = false; log('call disconnected'); stopLive(); }});
    call.on('error', (err) => {{ statusEl.textContent = 'Call error: ' + err.message; log('call error: ' + err.message); callBtn.disabled = false; }});
  }} catch (err) {{
    statusEl.textContent = err.message;
    log(String(err));
    callBtn.disabled = false;
  }}
}}

callBtn.addEventListener('click', async () => {{
  if (call) {{ call.disconnect(); call = null; return; }}
  await start();
}});
</script>
</body></html>"""


def normalize_phone(raw: str | None) -> str:
    """Phone numbers stay digits; browser identities keep their `client:` form."""
    value = (raw or "").strip()
    if value.startswith("client:"):
        ident = "".join(ch for ch in value.split(":", 1)[1] if ch.isalnum() or ch in "-_")
        return f"client:{ident[:32] or 'web'}"
    digits = "".join(ch for ch in value if ch.isdigit() or ch == "+")
    return digits or "unknown"
