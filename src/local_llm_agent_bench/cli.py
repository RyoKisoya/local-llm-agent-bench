"""Command line interface.

Configuration comes from environment variables only:
  BENCH_BASE_URL  e.g. http://127.0.0.1:8080/v1   (required)
  BENCH_MODEL     model id                          (required)
  BENCH_API_KEY   API key                           (optional)
  BENCH_RESULTS   JSONL results path                (default: results/runs.jsonl)
"""
from __future__ import annotations

import argparse
import os
import sys

from .client import ChatClient
from .runner import append_record, run_task, run_turn


def _repl(client: ChatClient, results_path: str, use_tools: bool = True,
          input_fn=input, print_fn=print) -> int:
    """Interactive mode: keep conversation history, exit on 'exit'/'quit'/EOF."""
    messages: list = []
    print_fn("Interactive mode. Type 'exit' to quit.")
    while True:
        try:
            line = input_fn("> ")
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            return 0
        prompt = line.strip()
        if prompt.lower() in ("exit", "quit"):
            return 0
        if not prompt:
            continue
        record = run_turn(client, messages, prompt, use_tools=use_tools)
        append_record(record, results_path)
        if record.success:
            print_fn(record.answer)
            print(f"[{record.latency_seconds}s, tools={record.tool_executions}]",
                  file=sys.stderr)
        else:
            print_fn(f"failed: {record.error}")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local-llm-agent-bench")
    sub = parser.add_subparsers(dest="command", required=True)
    p_chat = sub.add_parser("chat", help="plain chat (no tools)")
    p_chat.add_argument("prompt")
    p_tool = sub.add_parser("tool", help="chat with dummy tools enabled")
    p_tool.add_argument("prompt")
    p_repl = sub.add_parser("repl", help="interactive mode with conversation history")
    p_repl.add_argument("--no-tools", action="store_true",
                        help="disable dummy tools in interactive mode")
    args = parser.parse_args(argv)

    base_url = os.environ.get("BENCH_BASE_URL")
    model = os.environ.get("BENCH_MODEL")
    if not base_url or not model:
        print("BENCH_BASE_URL and BENCH_MODEL must be set", file=sys.stderr)
        return 2
    client = ChatClient(base_url, model, api_key=os.environ.get("BENCH_API_KEY") or None)
    results_path = os.environ.get("BENCH_RESULTS", "results/runs.jsonl")
    if args.command == "repl":
        return _repl(client, results_path, use_tools=not args.no_tools)
    record = run_task(client, args.prompt, use_tools=(args.command == "tool"))
    append_record(record, results_path)
    if record.success:
        print(record.answer)
        print(f"[{record.latency_seconds}s, tools={record.tool_executions}]", file=sys.stderr)
        return 0
    print(f"failed: {record.error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
