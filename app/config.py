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
    # WebRTC (Twilio Client). Access tokens are signed with an API Key; the
    # TwiML App is the Voice URL a browser call is handed to.
    twilio_api_key_sid: str = os.getenv("TWILIO_API_KEY_SID", "")
    twilio_api_key_secret: str = os.getenv("TWILIO_API_KEY_SECRET", "")
    twilio_twiml_app_sid: str = os.getenv("TWILIO_TWIML_APP_SID", "")
    token_ttl_seconds: int = int(os.getenv("TOKEN_TTL_SECONDS", "3600"))
    # How a call is handed to us: "media" = <Connect><Stream> (works on trial),
    # "relay" = <Connect><ConversationRelay> (needs an upgraded account).
    voice_mode: str = os.getenv("VOICE_MODE", "media").strip().lower()
    # Media Streams WebSocket has no Twilio signature; a shared secret in the
    # URL keeps the endpoint from being an open microphone when set.
    media_ws_secret: str = os.getenv("MEDIA_WS_SECRET", "")
    # Signature validation on the Voice webhook and the Relay WebSocket.
    validate_signature: bool = _env_bool("VALIDATE_TWILIO_SIGNATURE", True)

    # --- model ----------------------------------------------------------
    # stub | gemini | openai
    llm_provider: str = os.getenv("LLM_PROVIDER", "stub")
    # gemini-2.5-flash is closed to new accounts (404); 3.1-flash-lite is the
    # free-tier model that answers in ~1 s, which a phone turn can afford.
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.1-flash-lite")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    max_tool_rounds: int = int(os.getenv("MAX_TOOL_ROUNDS", "3"))
    # Reply length budget keeps turns short, which keeps the call feeling live.
    # 35 words ≈ 7-9 s of speech; the whole reply is synthesized sentence by
    # sentence, so the caller hears the first one while the rest is made.
    max_reply_words: int = int(os.getenv("MAX_REPLY_WORDS", "35"))

    # --- speech (Media Streams path) -------------------------------------
    # stub | free | openai.  free = Gemini STT + Edge neural TTS (0원).
    # openai does both directions: transcription + voice.
    speech_provider: str = os.getenv("SPEECH_PROVIDER", "stub").strip().lower()
    stt_model: str = os.getenv("STT_MODEL", "gpt-4o-mini-transcribe")
    tts_model: str = os.getenv("TTS_MODEL", "gpt-4o-mini-tts")
    # An Edge voice name (…Neural) wins; otherwise the free path picks a voice
    # by language, and OpenAI keeps using this as its voice name.
    tts_voice: str = os.getenv("TTS_VOICE", "sage")
    # Free path: Gemini model that reads the 8 kHz WAV, + edge-tts behaviour.
    gemini_stt_model: str = os.getenv("GEMINI_STT_MODEL", "gemini-3.1-flash-lite")
    free_tts_engine: str = os.getenv("FREE_TTS_ENGINE", "edge").strip().lower()
    free_tts_fallback: bool = _env_bool("FREE_TTS_FALLBACK", True)
    # +8% trims ~1 s off a two-sentence reply and still sounds unhurried.
    free_tts_rate: str = os.getenv("FREE_TTS_RATE", "+8%")
    openai_tts_speed: float = float(os.getenv("OPENAI_TTS_SPEED", "1.0"))
    # Endpointing: how loud, how long, how patient.
    # 1,500 sits between a phone speaker's echo leaking into the microphone
    # (measured RMS 618 at -12 dB) and a real voice (measured RMS 3,621).
    media_energy_threshold: int = int(os.getenv("MEDIA_ENERGY_THRESHOLD", "1500"))
    media_silence_ms: int = int(os.getenv("MEDIA_SILENCE_MS", "700"))
    media_min_speech_ms: int = int(os.getenv("MEDIA_MIN_SPEECH_MS", "200"))
    media_max_utterance_ms: int = int(os.getenv("MEDIA_MAX_UTTERANCE_MS", "15000"))
    # A reply begins with the character's own voice coming back off the phone's
    # speaker, so nothing in the first moments of playback can be the caller.
    barge_in_guard_ms: int = int(os.getenv("BARGE_IN_GUARD_MS", "400"))
    # Stopping her mid-sentence takes a real voice: this level for this many
    # consecutive 20 ms frames (3 × 20 ms = 60 ms).
    barge_in_threshold: int = int(os.getenv("BARGE_IN_THRESHOLD", "1500"))
    barge_in_frames: int = int(os.getenv("BARGE_IN_FRAMES", "3"))
    # A live stream sends a frame every 20 ms; silence this long means the call
    # is gone even when Twilio never sent a `stop`.
    media_idle_timeout_s: int = int(os.getenv("MEDIA_IDLE_TIMEOUT_S", "20"))

    # --- data -----------------------------------------------------------
    database_path: Path = Path(os.getenv("DATABASE_PATH", "data/hotline.sqlite3"))
    persona_path: Path = Path(
        os.getenv("PERSONA_PATH", "personas/dajung.json")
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

    def webrtc_ready(self) -> bool:
        """Can we mint a browser access token and hand the call to a TwiML App?"""
        signing = bool(
            (self.twilio_api_key_sid and self.twilio_api_key_secret)
            or (self.twilio_account_sid and self.twilio_auth_token)
        )
        return bool(self.twilio_account_sid and self.twilio_twiml_app_sid and signing)

    def speech_ready(self) -> bool:
        if self.speech_provider == "stub":
            return True
        if self.speech_provider == "free":
            # The free path needs no speech key, only the Gemini key to listen.
            return bool(self.gemini_api_key)
        if self.speech_provider == "openai":
            return bool(self.openai_api_key)
        return False


settings = Settings()
