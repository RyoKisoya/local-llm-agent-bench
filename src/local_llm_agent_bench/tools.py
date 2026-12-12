"""Side-effect-free dummy tools for tool-calling checks."""
from __future__ import annotations

import json


def _echo_text(text: str) -> str:
    return text


def _add_numbers(a: float, b: float) -> str:
    return str(a + b)


def _get_weather_stub(city: str) -> str:
    return f"{city}: sunny, 20C (stub)"


TOOLS = {
    "echo_text": {
        "func": _echo_text,
        "definition": {
            "type": "function",
            "function": {
                "name": "echo_text",
                "description": "Echo the given text back.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
        },
    },
    "add_numbers": {
        "func": _add_numbers,
        "definition": {
            "type": "function",
            "function": {
                "name": "add_numbers",
                "description": "Add two numbers and return the sum.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "b": {"type": "number"},
                    },
                    "required": ["a", "b"],
                },
            },
        },
    },
    "get_weather_stub": {
        "func": _get_weather_stub,
        "definition": {
            "type": "function",
            "function": {
                "name": "get_weather_stub",
                "description": "Get the weather for a city (stub, fixed answer).",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
    },
}


def tool_definitions() -> list:
    return [t["definition"] for t in TOOLS.values()]


def execute_tool(name: str, arguments_json: str) -> str:
    """Execute a dummy tool. Raises ValueError for unknown/invalid calls."""
    if name not in TOOLS:
        raise ValueError(f"unknown tool: {name}")
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid arguments JSON: {e}") from e
    if not isinstance(args, dict):
        raise ValueError("arguments must be a JSON object")
    return TOOLS[name]["func"](**args)
