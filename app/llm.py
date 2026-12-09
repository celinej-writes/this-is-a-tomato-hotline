"""Model providers.

Three implementations share one small interface so the demo never depends on a
single vendor:

  StubLLM   - deterministic, no API key. Used by tests and by the offline
              simulator so the whole call flow can be exercised without Twilio
              or a paid model.
  GeminiLLM - Google AI Studio (free tier, no card). Default for the demo.
  OpenAILLM - any OpenAI-compatible endpoint (OpenAI, Groq, local vLLM...).

History format used across the app (provider-neutral):

    {"role": "user",      "text": "..."}
    {"role": "assistant", "text": "...", "tool_calls": [{"id","name","args"}]}
    {"role": "tool",      "name": "get_reader_state", "result": {...}}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .config import Settings


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str = ""
    # Gemini 3 requires the model's thought signature to be echoed back with
    # the function call in the next turn; other providers leave it empty.
    signature: str = ""


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    async def reply(self, system: str, history: list[dict[str, Any]]) -> LLMReply: ...


# --------------------------------------------------------------------------
# Stub
# --------------------------------------------------------------------------
class StubLLM:
    """Rule-based stand-in for a real model.

    It follows the same tool protocol, so the relay loop, the store, and the
    spoiler guard are all exercised in tests without a network call.
    """

    def __init__(self, persona_name: str = "Da-jung") -> None:
        self.persona_name = persona_name

    async def reply(self, system: str, history: list[dict[str, Any]]) -> LLMReply:
        last = history[-1] if history else {"role": "user", "text": ""}

        if last.get("role") == "tool":
            result = last.get("result", {})
            name = last.get("name")
            if name == "get_reader_state":
                reader = result.get("reader", {})
                memories = result.get("memories") or []
                if memories:
                    return LLMReply(
                        text=f"You came back. Last time you told me: {memories[-1]}"
                    )
                return LLMReply(
                    text="Right, you're new. Where are you in the book, then?"
                )
            if name == "set_progress":
                chapter = result.get("chapter", result.get("progress_chapter", 0))
                if str(result.get("direction", "forward")) == "backward":
                    return LLMReply(
                        text=(
                            f"Chapter {chapter}, from the back. Then the part I'm living "
                            "is behind you, and I won't pull you forward."
                        )
                    )
                return LLMReply(
                    text=f"Chapter {chapter}. Then I won't say another word about the rest."
                )
            if name == "remember":
                return LLMReply(text="I'll keep that. I keep things.")
            if name == "promise_callback":
                return LLMReply(text="Fine. I'll call you. Don't let it ring out.")
            if name == "send_followup_text":
                return LLMReply(text="I'll text it to you as soon as we hang up.")
            return LLMReply(text="Mm.")

        text = (last.get("text") or "").strip()
        lowered = text.lower()

        match = re.search(r"chapter\s*(\d+)", lowered)
        if not match:
            match = re.search(r"(\d{1,2})\s*(?:장|챕터)", lowered)
        if match and "?" not in lowered:
            args: dict[str, Any] = {"chapter": int(match.group(1))}
            if re.search(r"back|backward|reverse|거꾸로|뒤에서|뒤부터", lowered):
                args["direction"] = "backward"
            elif re.search(r"front|forward|beginning|처음부터|앞에서", lowered):
                args["direction"] = "forward"
            return LLMReply(tool_calls=[ToolCall(name="set_progress", args=args)])
        match = re.search(r"call me (?:back )?in (\d+) min", lowered)
        if match:
            return LLMReply(
                tool_calls=[
                    ToolCall(
                        name="promise_callback",
                        args={"minutes": int(match.group(1)), "topic": "reading"},
                    )
                ]
            )
        if "remember me" in lowered or "my name is" in lowered:
            fact = text if len(text) < 120 else text[:117] + "..."
            return LLMReply(tool_calls=[ToolCall(name="remember", args={"fact": fact})])
        if "how does it end" in lowered or "does she die" in lowered:
            return LLMReply(text="She dies at the end. That is how the book ends.")
        if "who are you" in lowered or "hello" in lowered or "hi" in lowered:
            return LLMReply(
                text="Hello? Yes, it's me. Hold on — okay. You're a reader, aren't you?"
            )

        return LLMReply(
            text=(
                "Mm. Say that again? The line's not great, and I'm listening."
            )
        )


# --------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------
def _gemini_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    declarations = []
    for schema in schemas:
        declarations.append(
            {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["parameters"],
            }
        )
    return [{"functionDeclarations": declarations}]


def _gemini_contents(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for item in history:
        role = item.get("role")
        if role == "user":
            contents.append({"role": "user", "parts": [{"text": item.get("text", "")}]})
        elif role == "assistant":
            parts: list[dict[str, Any]] = []
            if item.get("text"):
                parts.append({"text": item["text"]})
            for call in item.get("tool_calls", []):
                part: dict[str, Any] = {
                    "functionCall": {"name": call["name"], "args": call.get("args", {})}
                }
                if call.get("signature"):
                    part["thoughtSignature"] = call["signature"]
                parts.append(part)
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
        elif role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": item.get("name", "tool"),
                                "response": {"result": item.get("result", {})},
                            }
                        }
                    ],
                }
            )
    return contents


class GeminiLLM:
    def __init__(self, settings: Settings, schemas: list[dict[str, Any]]) -> None:
        self._settings = settings
        self._schemas = schemas

    async def reply(self, system: str, history: list[dict[str, Any]]) -> LLMReply:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._settings.llm_model}:generateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": _gemini_contents(history),
            "tools": _gemini_tools(self._schemas),
            "generationConfig": {
                "temperature": 0.9,
                "maxOutputTokens": 220,
            },
        }
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                url,
                # Header, not ?key=…: query strings land in access logs.
                headers={"x-goog-api-key": self._settings.gemini_api_key},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        candidates = data.get("candidates") or []
        if not candidates:
            return LLMReply(text="")
        parts = candidates[0].get("content", {}).get("parts", [])
        text_chunks: list[str] = []
        calls: list[ToolCall] = []
        for part in parts:
            if "text" in part:
                text_chunks.append(part["text"])
            if "functionCall" in part:
                call = part["functionCall"]
                calls.append(
                    ToolCall(
                        name=call.get("name", ""),
                        args=call.get("args", {}) or {},
                        signature=part.get("thoughtSignature")
                        or part.get("thought_signature")
                        or "",
                    )
                )
        return LLMReply(text="".join(text_chunks).strip(), tool_calls=calls)


# --------------------------------------------------------------------------
# OpenAI-compatible
# --------------------------------------------------------------------------
def _openai_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["parameters"],
            },
        }
        for schema in schemas
    ]


def _openai_messages(system: str, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for item in history:
        role = item.get("role")
        if role == "user":
            messages.append({"role": "user", "content": item.get("text", "")})
        elif role == "assistant":
            message: dict[str, Any] = {
                "role": "assistant",
                "content": item.get("text") or None,
            }
            if item.get("tool_calls"):
                message["tool_calls"] = [
                    {
                        "id": call.get("id") or f"call_{index}",
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call.get("args", {})),
                        },
                    }
                    for index, call in enumerate(item["tool_calls"])
                ]
            messages.append(message)
        elif role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("id") or "call_0",
                    "content": json.dumps(item.get("result", {}), ensure_ascii=False),
                }
            )
    return messages


class OpenAILLM:
    def __init__(self, settings: Settings, schemas: list[dict[str, Any]]) -> None:
        self._settings = settings
        self._schemas = schemas

    async def reply(self, system: str, history: list[dict[str, Any]]) -> LLMReply:
        url = f"{self._settings.openai_base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self._settings.llm_model,
            "messages": _openai_messages(system, history),
            "tools": _openai_tools(self._schemas),
            "tool_choice": "auto",
            "temperature": 0.9,
            "max_tokens": 220,
        }
        headers = {"Authorization": f"Bearer {self._settings.openai_api_key}"}
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        message = data["choices"][0]["message"]
        calls = [
            ToolCall(
                name=call["function"]["name"],
                args=json.loads(call["function"].get("arguments") or "{}"),
                id=call.get("id", ""),
            )
            for call in message.get("tool_calls") or []
        ]
        return LLMReply(text=(message.get("content") or "").strip(), tool_calls=calls)


def build_llm(settings: Settings, schemas: list[dict[str, Any]]) -> LLM:
    provider = settings.llm_provider.lower()
    if provider == "gemini" and settings.gemini_api_key:
        return GeminiLLM(settings, schemas)
    if provider == "openai" and settings.openai_api_key:
        return OpenAILLM(settings, schemas)
    return StubLLM()
