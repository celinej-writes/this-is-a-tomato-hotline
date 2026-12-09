"""Twilio Access Tokens for the browser (Voice JS SDK / WebRTC).

Twilio's client SDKs authenticate with a short-lived JWT. The token is signed
with an API Key secret (or, on older accounts, the Account Auth Token, in which
case `iss` is the Account SID). We mint it here with hashlib/hmac so the demo
needs no extra dependency, and keep the signed payload small:

    header  {"typ":"JWT","alg":"HS256","cty":"twilio-fpa;v=1"}
    payload {"jti","iss","sub","iat","exp",
             "grants":{"identity":..., "voice":{"outgoing":{"application_sid":...}}}}

`VoiceGrant.outgoing.application_sid` points at the TwiML App whose Voice URL
is our `/voice/webrtc`, so a browser can call us and nothing else. Incoming is
off, which keeps a public demo token from being a way to ring strangers.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


@dataclass
class AccessToken:
    token: str
    identity: str
    expires_at: int
    ttl: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "identity": self.identity,
            "expires_at": self.expires_at,
            "ttl": self.ttl,
        }


def create_access_token(
    *,
    account_sid: str,
    identity: str,
    app_sid: str,
    api_key_sid: str = "",
    secret: str = "",
    ttl: int = 3600,
    now: int | None = None,
) -> AccessToken:
    """Mint a Voice access token for one browser identity."""
    if not account_sid:
        raise ValueError("account_sid is required")
    if not app_sid:
        raise ValueError("app_sid (TwiML App SID) is required")
    issuer = api_key_sid or account_sid
    if not secret:
        raise ValueError("a signing secret is required")

    issued = int(now if now is not None else time.time())
    expires = issued + max(60, int(ttl))
    header = {"typ": "JWT", "alg": "HS256", "cty": "twilio-fpa;v=1"}
    payload = {
        "jti": f"{issuer}-{secrets.token_hex(8)}",
        "iss": issuer,
        "sub": account_sid,
        "iat": issued,
        "exp": expires,
        "grants": {
            "identity": identity,
            "voice": {
                "outgoing": {"application_sid": app_sid},
                "incoming": {"allow": False},
            },
        },
    }
    signing_input = (
        _b64url(json.dumps(header, separators=(",", ":")).encode())
        + "."
        + _b64url(json.dumps(payload, separators=(",", ":")).encode())
    )
    signature = hmac.new(
        secret.encode(), signing_input.encode(), hashlib.sha256
    ).digest()
    token = f"{signing_input}.{_b64url(signature)}"
    return AccessToken(token=token, identity=identity, expires_at=expires, ttl=expires - issued)


def decode(token: str) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Return (header, payload, signature_present). Does not verify."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("not a JWT")
    header = json.loads(_b64url_decode(parts[0]))
    payload = json.loads(_b64url_decode(parts[1]))
    return header, payload, bool(parts[2])


def verify(token: str, secret: str) -> bool:
    parts = token.split(".")
    if len(parts) != 3:
        return False
    signing_input = f"{parts[0]}.{parts[1]}"
    expected = _b64url(
        hmac.new(secret.encode(), signing_input.encode(), hashlib.sha256).digest()
    )
    return hmac.compare_digest(expected, parts[2])


def new_identity(prefix: str = "reader") -> str:
    """A stable-ish, unguessable identity for a browser caller."""
    return f"{prefix}-{secrets.token_hex(4)}"
