"""Browser path and HTTP surface: access token, TwiML, the page a judge opens.

The Twilio account is not needed for any of this; the tests assert the shapes
Twilio will consume and the failure mode when the deployment is not configured.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app, build_twiml, media_twiml, relay_twiml  # noqa: E402
from app.persona import load_persona  # noqa: E402
from app.token import create_access_token, decode, verify  # noqa: E402

PERSONA_PATH = Path(__file__).resolve().parents[1] / "personas" / "dajung.json"


@pytest.fixture(scope="module")
def persona():
    return load_persona(PERSONA_PATH)


# ---------------------------------------------------------------------------
# Access token
# ---------------------------------------------------------------------------
def test_access_token_shape_and_grants() -> None:
    token = create_access_token(
        account_sid="AC" + "0" * 32,
        identity="web-abc123",
        app_sid="AP" + "1" * 32,
        api_key_sid="SK" + "2" * 32,
        secret="test-secret",
        ttl=900,
        now=1_700_000_000,
    )
    header, payload, has_sig = decode(token.token)
    assert has_sig
    assert header == {"typ": "JWT", "alg": "HS256", "cty": "twilio-fpa;v=1"}
    assert payload["iss"] == "SK" + "2" * 32
    assert payload["sub"] == "AC" + "0" * 32
    assert payload["exp"] - payload["iat"] == 900
    assert payload["grants"]["identity"] == "web-abc123"
    assert payload["grants"]["voice"]["outgoing"]["application_sid"] == "AP" + "1" * 32
    assert payload["grants"]["voice"]["incoming"]["allow"] is False
    assert verify(token.token, "test-secret")
    assert not verify(token.token, "wrong-secret")


def test_access_token_can_be_signed_with_the_account_secret() -> None:
    token = create_access_token(
        account_sid="AC" + "0" * 32,
        identity="web-abc123",
        app_sid="AP" + "1" * 32,
        secret="account-auth-token",
    )
    _header, payload, _sig = decode(token.token)
    assert payload["iss"] == payload["sub"]  # legacy account-signed token
    assert verify(token.token, "account-auth-token")


def test_access_token_requires_an_app_sid() -> None:
    with pytest.raises(ValueError):
        create_access_token(
            account_sid="AC1", identity="x", app_sid="", secret="s"
        )


# ---------------------------------------------------------------------------
# TwiML
# ---------------------------------------------------------------------------
def test_media_twiml_carries_parameters() -> None:
    xml = media_twiml(
        {"character": "dajung", "caller": "client:web-1", "direction": "backward", "chapter": "12"},
        stream_url="wss://example.com/media",
        action_url="https://example.com/voice/action",
    )
    assert "<Connect" in xml and "<Stream url=\"wss://example.com/media\">" in xml
    assert '<Parameter name="direction" value="backward"/>' in xml
    assert '<Parameter name="chapter" value="12"/>' in xml
    assert 'action="https://example.com/voice/action"' in xml


def test_relay_twiml_is_the_upgrade_path(persona) -> None:
    xml = relay_twiml(persona, "Hello?", ws_url="wss://example.com/ws")
    assert "<ConversationRelay" in xml and 'url="wss://example.com/ws"' in xml
    assert 'welcomeGreeting="Hello?"' in xml


def test_build_twiml_uses_media_mode_by_default(persona) -> None:
    xml = build_twiml({"direction": "from the back", "chapter": "12"}, "client:web-1")
    assert "<Stream" in xml
    assert '<Parameter name="direction" value="backward"/>' in xml
    assert '<Parameter name="caller" value="client:web-1"/>' in xml


def test_build_twiml_ignores_a_non_numeric_chapter(persona) -> None:
    xml = build_twiml({"chapter": "the end"}, "client:web-1")
    assert "chapter" not in xml


def test_twiml_is_well_formed_xml(persona) -> None:
    import xml.etree.ElementTree as ET

    for xml in (
        media_twiml({"character": "dajung", "caller": "client:web&1"}),
        relay_twiml(persona, 'Hello? <you> "reader"'),
        build_twiml({"direction": "backward", "chapter": "7"}, "client:web-1"),
    ):
        root = ET.fromstring(xml)
        assert root.tag == "Response"


# ---------------------------------------------------------------------------
# HTTP surface
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_healthz(client) -> None:
    data = client.get("/healthz").json()
    assert data["ok"] is True
    assert data["persona"] == "dajung"
    assert data["chapters"] == 40
    assert data["voice_mode"] == "media"
    assert data["trial_safe"] is True


def test_token_without_twilio_settings_explains_what_is_missing(client) -> None:
    response = client.get("/token?identity=web-test")
    assert response.status_code == 503
    body = response.json()
    assert body["ok"] is False and body["error"] == "webrtc_not_configured"
    assert "TWILIO_TWIML_APP_SID" in body["need"]


def test_voice_webhook_returns_twiml(client) -> None:
    response = client.post(
        "/voice",
        data={"From": "+821012345678", "To": "+15550123456", "CallSid": "CA1"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/xml")
    assert "<Stream" in response.text


def test_webrtc_webhook_passes_the_readers_knobs(client) -> None:
    response = client.post(
        "/voice/webrtc",
        data={
            "From": "client:web-abc",
            "To": "client:web-abc",
            "CallSid": "CA2",
            "direction": "from the back",
            "chapter": "39",
        },
    )
    assert response.status_code == 200
    assert '<Parameter name="direction" value="backward"/>' in response.text
    assert '<Parameter name="chapter" value="39"/>' in response.text


def test_webcall_page_loads_the_sdk(client) -> None:
    page = client.get("/webcall")
    assert page.status_code == 200
    assert "twilio.min.js" in page.text
    assert "/token?identity=" in page.text
    assert "/demo/live/" in page.text
    assert "backward" in page.text
    assert "Da-jung" in page.text


def test_demo_pages(client) -> None:
    assert client.get("/demo").status_code == 200
    state = client.get("/demo/reader/client:web-abc").json()
    assert state["reading"]["total"] == 40
    assert client.get("/").status_code in (200, 307)


def test_demo_live_is_idle_when_nothing_is_happening(client) -> None:
    data = client.get("/demo/live/client:nobody").json()
    assert data["ok"] is True and data["identity"] == "client:nobody"
    assert data["status"] == "idle" and data["turns"] == 0
    assert data["heard"] == "" and data["said"] == ""


def test_media_websocket_speaks_the_greeting_and_stores_the_position(client) -> None:
    with client.websocket_connect("/media") as ws:
        ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        ws.send_json(
            {
                "event": "start",
                "streamSid": "MZTEST",
                "start": {
                    "streamSid": "MZTEST",
                    "callSid": "CATEST",
                    "customParameters": {
                        "caller": "client:ws-test",
                        "direction": "backward",
                        "chapter": "12",
                    },
                },
            }
        )
        medias = 0
        marked = False
        for _ in range(400):
            message = ws.receive_json()
            if message["event"] == "media":
                assert message["streamSid"] == "MZTEST"
                assert message["media"]["payload"]
                medias += 1
            if message["event"] == "mark":
                marked = True
                break
    assert medias > 0 and marked

    state = client.get("/demo/reader/client:ws-test").json()
    assert state["reader"]["reading_direction"] == "backward"
    assert state["reader"]["progress_chapter"] == 12

    live = client.get("/demo/live/client:ws-test").json()
    assert live["identity"] == "client:ws-test"
    # the socket is closed now, so the call is recorded as ended — not left open
    assert live["status"] == "ended"
    assert live["chapter"] == 12 and live["direction"] == "backward"
    assert live["turns"] == 0
    calls = client.get("/demo")  # the author view still renders
    assert calls.status_code == 200
