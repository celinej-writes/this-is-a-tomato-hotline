"""Runtime configuration for the Character Hotline service.

Every value comes from the environment so that the same code runs locally,
on Render/Fly.io, and in the hackathon deployment without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass(frozen=True)
class Settings:
    # --- public address -------------------------------------------------
    # Host (and optional port) that Twilio can reach, without scheme.
    # e.g. "character-hotline.onrender.com" or "abcd1234.ngrok-free.app"
    public_host: str = os.getenv("PUBLIC_HOST", "localhost:8000")
    public_scheme: str = os.getenv("PUBLIC_SCHEME", "https")
    # "auto" derives wss:// when the scheme is https, ws:// otherwise.
    websocket_scheme: str = os.getenv("WEBSOCKET_SCHEME", "auto")

    # --- Twilio credentials ---------------------------------------------
    twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_from_number: str = os.getenv("TWILIO_FROM_NUMBER", "")
    # Signature validation on the Voice webhook and the Relay WebSocket.
    validate_signature: bool = _env_bool("VALIDATE_TWILIO_SIGNATURE", True)

    # --- model ----------------------------------------------------------
    # stub | gemini | openai
    llm_provider: str = os.getenv("LLM_PROVIDER", "stub")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    max_tool_rounds: int = int(os.getenv("MAX_TOOL_ROUNDS", "3"))
    # Reply length budget keeps turns short, which keeps the call feeling live.
    max_reply_words: int = int(os.getenv("MAX_REPLY_WORDS", "60"))

    # --- data -----------------------------------------------------------
    database_path: Path = Path(os.getenv("DATABASE_PATH", "data/hotline.sqlite3"))
    persona_path: Path = Path(
        os.getenv("PERSONA_PATH", "personas/miso.json")
    )

    # --- background worker ---------------------------------------------
    callback_poll_seconds: int = int(os.getenv("CALLBACK_POLL_SECONDS", "20"))

    @property
    def websocket_base(self) -> str:
        if self.websocket_scheme == "auto":
            scheme = "wss" if self.public_scheme == "https" else "ws"
        else:
            scheme = self.websocket_scheme
        return f"{scheme}://{self.public_host}"

    @property
    def http_base(self) -> str:
        return f"{self.public_scheme}://{self.public_host}"

    def twilio_ready(self) -> bool:
        return bool(
            self.twilio_account_sid and self.twilio_auth_token and self.twilio_from_number
        )


settings = Settings()
