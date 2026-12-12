import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_llm_agent_bench.client import ChatClient
from local_llm_agent_bench.runner import run_task
from local_llm_agent_bench.tools import execute_tool


def fake_transport_factory(responses):
    calls = []

    def transport(url, payload, headers, timeout):
        calls.append(copy.deepcopy(payload))
        return responses[len(calls) - 1]

    return transport, calls


def chat_response(content=None, tool_calls=None):
    return {
        "choices": [{
            "message": {"content": content, "tool_calls": tool_calls},
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class TestBench(unittest.TestCase):
    def test_plain_chat(self):
        transport, _ = fake_transport_factory([chat_response(content="hello")])
        client = ChatClient("http://localhost:9/v1", "m", transport=transport)
        record = run_task(client, "hi", use_tools=False)
        self.assertTrue(record.success)
        self.assertEqual(record.answer, "hello")
        self.assertEqual(record.tool_executions, 0)

    def test_tool_round_trip(self):
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "add_numbers", "arguments": json.dumps({"a": 2, "b": 3})},
        }
        transport, calls = fake_transport_factory([
            chat_response(tool_calls=[tool_call]),
            chat_response(content="The sum is 5"),
        ])
        client = ChatClient("http://localhost:9/v1", "m", transport=transport)
        record = run_task(client, "what is 2+3?")
        self.assertTrue(record.success)
        self.assertEqual(record.tool_executions, 1)
        # tool result was sent back
        tool_messages = [m for m in calls[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(tool_messages[0]["content"], "5")

    def test_unknown_tool_not_executed(self):
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "delete_everything", "arguments": "{}"},
        }
        transport, _ = fake_transport_factory([
            chat_response(tool_calls=[tool_call]),
            chat_response(content="sorry"),
        ])
        client = ChatClient("http://localhost:9/v1", "m", transport=transport)
        record = run_task(client, "do it")
        self.assertEqual(record.tool_executions, 0)

    def test_execute_tool_rejects_bad_json(self):
        with self.assertRaises(ValueError):
            execute_tool("echo_text", "{not json")


if __name__ == "__main__":
    unittest.main()


class TestInteractive(unittest.TestCase):
    def test_history_is_kept_across_turns(self):
        from local_llm_agent_bench.runner import run_turn
        transport, calls = fake_transport_factory([
            chat_response(content="Nice to meet you, Taro."),
            chat_response(content="Your name is Taro."),
        ])
        client = ChatClient("http://localhost:9/v1", "m", transport=transport)
        messages = []
        run_turn(client, messages, "My name is Taro.", use_tools=False)
        record = run_turn(client, messages, "What is my name?", use_tools=False)
        self.assertTrue(record.success)
        sent = calls[1]["messages"]
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "user"])
        self.assertIn("Taro", sent[0]["content"])

    def test_repl_exits_on_exit(self):
        import tempfile
        from local_llm_agent_bench.cli import _repl
        transport, _ = fake_transport_factory([chat_response(content="hello")])
        client = ChatClient("http://localhost:9/v1", "m", transport=transport)
        inputs = iter(["hi", "exit"])
        outputs = []
        with tempfile.TemporaryDirectory() as d:
            rc = _repl(client, f"{d}/runs.jsonl",
                       input_fn=lambda prompt="": next(inputs),
                       print_fn=outputs.append)
        self.assertEqual(rc, 0)
        self.assertIn("hello", outputs)
