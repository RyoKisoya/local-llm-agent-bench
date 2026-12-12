"""Minimal OpenAI-compatible chat client (standard library only)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class BenchError(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _default_transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    # No proxy from environment, no redirect following: talk only to base_url.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise BenchError(f"HTTP {e.code}: {body[:500]}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise BenchError(f"connection error: {e}") from e
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise BenchError(f"invalid JSON response: {body[:200]}") from e


@dataclass
class ChatResult:
    content: str
    tool_calls: list
    finish_reason: str | None
    usage: dict | None
    latency_seconds: float
    raw: dict


class ChatClient:
    """Client for an OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 120.0, transport=None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.transport = transport or _default_transport

    def chat(self, messages: list, tools: list | None = None,
             temperature: float = 0.2, max_tokens: int = 2048) -> ChatResult:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        start = time.monotonic()
        raw = self.transport(f"{self.base_url}/chat/completions", payload, headers, self.timeout)
        latency = time.monotonic() - start
        try:
            choice = raw["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise BenchError(f"unexpected response shape: {str(raw)[:300]}") from e
        return ChatResult(
            content=message.get("content") or "",
            tool_calls=message.get("tool_calls") or [],
            finish_reason=choice.get("finish_reason"),
            usage=raw.get("usage"),
            latency_seconds=latency,
            raw=raw,
        )
