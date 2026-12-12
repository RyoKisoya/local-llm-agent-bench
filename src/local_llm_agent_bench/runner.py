"""Run a chat / tool-calling task and record the outcome."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .client import BenchError, ChatClient
from .tools import execute_tool, tool_definitions

MAX_TOOL_EXECUTIONS = 10


@dataclass
class RunRecord:
    started_at: str
    model: str
    prompt: str
    success: bool
    latency_seconds: float
    tool_executions: int = 0
    answer: str = ""
    error: str = ""
    events: list = field(default_factory=list)


def run_task(client: ChatClient, prompt: str, use_tools: bool = True) -> RunRecord:
    return run_turn(client, [], prompt, use_tools=use_tools)


def run_turn(client: ChatClient, messages: list, prompt: str,
             use_tools: bool = True) -> RunRecord:
    """Run one turn, appending user/assistant/tool messages to `messages`
    in place so a caller can keep conversation history across turns."""
    record = RunRecord(
        started_at=datetime.now(timezone.utc).isoformat(),
        model=client.model,
        prompt=prompt,
        success=False,
        latency_seconds=0.0,
    )
    messages.append({"role": "user", "content": prompt})
    tools = tool_definitions() if use_tools else None
    start = time.monotonic()
    try:
        while True:
            result = client.chat(messages, tools=tools)
            record.events.append({
                "type": "chat",
                "latency_seconds": round(result.latency_seconds, 3),
                "finish_reason": result.finish_reason,
                "tool_calls": len(result.tool_calls),
            })
            if not result.tool_calls:
                record.answer = result.content
                record.success = True
                messages.append({"role": "assistant", "content": result.content})
                break
            messages.append({
                "role": "assistant",
                "content": result.content or None,
                "tool_calls": result.tool_calls,
            })
            for call in result.tool_calls:
                if record.tool_executions >= MAX_TOOL_EXECUTIONS:
                    raise BenchError("tool execution limit reached")
                fn = call.get("function", {})
                name = fn.get("name", "")
                arguments = fn.get("arguments", "")
                try:
                    output = execute_tool(name, arguments)
                    record.tool_executions += 1
                    record.events.append({"type": "tool", "name": name, "ok": True})
                except Exception as e:  # invalid call: report back, do not execute
                    output = f"error: {e}"
                    record.events.append({"type": "tool", "name": name, "ok": False, "error": str(e)})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": output,
                })
    except BenchError as e:
        record.error = str(e)
    record.latency_seconds = round(time.monotonic() - start, 3)
    return record


def append_record(record: RunRecord, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
