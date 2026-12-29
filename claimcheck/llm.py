"""Client for any server that speaks the OpenAI chat-completions format.

OpenAI, Gemini, Groq, Ollama and vLLM all offer this format, so changing
provider means changing LLM_BASE_URL and LLM_MODEL, not the code.
"""

import asyncio
import json
import random
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .config import Settings

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """The model could not be reached or sent something unusable."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text from the model, not trusted yet


@dataclass
class Reply:
    message: dict  # the assistant message, ready to append to the conversation
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0


class ChatModel(Protocol):
    name: str

    async def chat(self, messages: list[dict], tools: list[dict],
                   force_tool: str | None = None) -> Reply: ...


class OpenAICompatible:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None,
                 retries: int = 5, backoff_s: float = 1.0):
        self.name = settings.llm_model
        self._url = settings.llm_base_url.rstrip("/") + "/chat/completions"
        self._headers = (
            {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {})
        self._client = client or httpx.AsyncClient(timeout=60)
        self._retries = retries
        self._backoff_s = backoff_s

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, messages: list[dict], tools: list[dict],
                   force_tool: str | None = None) -> Reply:
        body = {"model": self.name, "messages": messages, "tools": tools, "tool_choice": "auto"}
        if force_tool:
            body["tool_choice"] = {"type": "function", "function": {"name": force_tool}}
        data = await self._post(body)
        try:
            message = data["choices"][0]["message"]
            calls = [ToolCall(c["id"], c["function"]["name"], c["function"]["arguments"] or "{}")
                     for c in message.get("tool_calls") or []]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError("The model server sent a reply in an unexpected format.") from error
        return Reply(message, calls, (data.get("usage") or {}).get("total_tokens", 0))

    async def _post(self, body: dict) -> dict:
        problem = ""
        for attempt in range(self._retries + 1):
            wait = self._backoff_s * 2**attempt * (0.5 + random.random() / 2)
            try:
                response = await self._client.post(self._url, headers=self._headers, json=body)
            except httpx.ConnectError as error:
                raise LLMError("Could not connect to LLM_BASE_URL. Check it is right.") from error
            except httpx.TransportError as error:
                problem = f"could not reach the model server ({type(error).__name__})"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except json.JSONDecodeError as error:
                        raise LLMError("The model server did not return JSON.") from error
                problem = f"the model server returned HTTP {response.status_code}"
                if response.status_code not in RETRY_STATUS:
                    raise LLMError(f"{problem}: {response.text[:200]}")
                retry_after = response.headers.get("retry-after", "")
                if retry_after.isdigit():
                    wait = min(float(retry_after), 30.0)
            if attempt < self._retries:
                await asyncio.sleep(wait)
        raise LLMError(f"Gave up after {self._retries + 1} attempts: {problem}.")
