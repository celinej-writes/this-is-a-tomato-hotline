"""Character Hotline — FastAPI entrypoint.

Endpoints
    GET  /healthz            liveness probe
    POST /voice              Twilio Voice webhook -> TwiML that opens Conversation Relay
    POST /voice/action       Connect action callback (call ended / failed)
    WS   /ws                 Conversation Relay realtime channel
    POST /calls/outbound     start an outbound call (hosted trigger for judges)
    GET  /demo               small author dashboard (reader state, recent calls)
    GET  /demo/reader/{phone} JSON state for one reader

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
from fastapi import BackgroundTasks, FastAPI, Form, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from .config import settings
from .llm import build_llm
from .persona import load_persona
from .relay import RelaySession, normalize_phone
from .store import Store
from .tools import TOOL_SCHEMAS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("hotline")

PERSONA = load_persona(settings.persona_path)
STORE = Store(settings.database_path)
LLM = build_llm(settings, TOOL_SCHEMAS)

TWILIO_API = "https://api.twilio.com/2010-04-01"


# ---------------------------------------------------------------------------
# Twilio REST helpers
# ---------------------------------------------------------------------------
def _twilio_auth() -> tuple[str, str]:
    return settings.twilio_account_sid, settings.twilio_auth_token


async def send_sms(to: str, body: str) -> bool:
    if not settings.twilio_ready():
        logger.info("SMS skipped (Twilio not configured): to=%s", to)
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
    """Place a real outbound call that connects to the same Relay flow."""
    if not settings.twilio_ready():
        return {"ok": False, "error": "twilio not configured"}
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
# Background callback worker
# ---------------------------------------------------------------------------
async def callback_worker() -> None:
    """Fires the outbound calls the character promised during a call."""
    while True:
        try:
            for item in STORE.due_callbacks():
                result = await place_call(item["phone"])
                STORE.mark_callback(item["id"], "sent" if result.get("ok") else "failed")
                logger.info("callback %s -> %s (%s)", item["id"], item["phone"], result)
        except Exception:  # keep the worker alive through transient failures
            logger.exception("callback worker error")
        await asyncio.sleep(max(5, settings.callback_poll_seconds))


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(callback_worker())
    logger.info("Character Hotline up. persona=%s llm=%s host=%s",
                PERSONA.id, settings.llm_provider, settings.public_host)
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Character Hotline", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Voice webhook -> TwiML
# ---------------------------------------------------------------------------
@app.post("/voice")
async def voice(request: Request, character: str | None = None) -> Response:
    form = dict(await request.form())
    signature = request.headers.get("X-Twilio-Signature")
    if not valid_signature(str(request.url), form, signature):
        return PlainTextResponse("invalid signature", status_code=403)

    caller = normalize_phone(form.get("From"))
    reader = STORE.get_or_create_reader(caller)
    greeting = PERSONA.greeting
    if not reader.is_new:
        greeting = f"{greeting} You called before, didn't you. I remember."

    ws_url = f"{settings.websocket_base}/ws"
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect action="{escape(settings.http_base)}/voice/action">
    <ConversationRelay url={quoteattr(ws_url)}
        welcomeGreeting={quoteattr(greeting)}
        voice={quoteattr(PERSONA.voice)}
        ttsLanguage={quoteattr(PERSONA.tts_language)}
        transcriptionLanguage={quoteattr(PERSONA.transcription_language)}
        interruptible="true"
        dtmfDetection="true"
        speechTimeout="auto"
        applicationReconnect="true">
      <Parameter name="character" value={quoteattr(character or PERSONA.id)}/>
      <Parameter name="caller" value={quoteattr(caller)}/>
    </ConversationRelay>
  </Connect>
</Response>"""
    return Response(content=twiml, media_type="application/xml")


@app.post("/voice/action")
async def voice_action(request: Request) -> Response:
    form = dict(await request.form())
    logger.info("call action: %s", form.get("CallStatus"))
    return Response(content="ok", media_type="text/plain")


# ---------------------------------------------------------------------------
# Realtime channel
# ---------------------------------------------------------------------------
@app.websocket("/ws")
async def relay_socket(websocket: WebSocket) -> None:
    signature = websocket.headers.get("X-Twilio-Signature")
    url = f"{settings.websocket_base}/ws"
    if not valid_signature(url, {}, signature):
        await websocket.close(code=1008)
        return

    await websocket.accept()
    phone = "unknown"
    call_sid = None
    session: RelaySession | None = None

    async def send(payload: dict[str, Any]) -> None:
        await websocket.send_json(payload)

    try:
        while True:
            data = await websocket.receive_json()
            if session is None and data.get("type") == "setup":
                phone = normalize_phone(data.get("from"))
                call_sid = data.get("callSid")
                session = RelaySession(
                    send=send,
                    store=STORE,
                    persona=PERSONA,
                    llm=LLM,
                    settings=settings,
                    phone=phone,
                    call_sid=call_sid,
                    sms_sender=send_sms,
                )
                # learn the caller's name from the reader if known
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
            "llm": settings.llm_provider,
            "twilio_configured": settings.twilio_ready(),
        }
    )


# ---------------------------------------------------------------------------
# Author-facing demo dashboard
# ---------------------------------------------------------------------------
@app.get("/demo/reader/{phone}")
async def demo_reader(phone: str) -> JSONResponse:
    return JSONResponse(STORE.dump_reader(normalize_phone(phone)))


@app.get("/demo", response_class=HTMLResponse)
async def demo_home() -> str:
    calls = STORE.call_log(15)
    rows = "".join(
        f"<tr><td>{c['phone']}</td><td>{c['started_at'][:19]}</td>"
        f"<td>{c['turns']}</td><td>{(c.get('summary') or '')}</td></tr>"
        for c in calls
    ) or "<tr><td colspan=4>no calls yet</td></tr>"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Character Hotline — author view</title>
<style>
 body{{font-family:ui-sans-serif,system-ui;margin:40px;max-width:820px}}
 h1{{font-size:20px}} table{{border-collapse:collapse;width:100%}}
 td,th{{border-bottom:1px solid #eee;padding:8px;text-align:left;font-size:14px}}
 code{{background:#f4f4f4;padding:2px 4px;border-radius:4px}}
</style></head>
<body>
 <h1>{PERSONA.display_name} — call log</h1>
 <p>Persona <code>{PERSONA.id}</code> · chapters {PERSONA.chapters_total} ·
    model <code>{settings.llm_provider}</code> · relay <code>{settings.websocket_base}/ws</code></p>
 <table><tr><th>caller</th><th>started (UTC)</th><th>turns</th><th>summary</th></tr>{rows}</table>
</body></html>"""
