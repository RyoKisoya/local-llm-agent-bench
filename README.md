# local-llm-agent-bench

Minimal checks for a local LLM served behind an OpenAI-compatible API
(for example Strata, llama.cpp server, or any other `/v1/chat/completions`
endpoint). Standard library only; no installation of dependencies needed.

What it does today:

- Connect to an OpenAI-compatible API
- Plain chat response
- Tool calling with side-effect-free dummy tools
  (`echo_text`, `add_numbers`, `get_weather_stub`)
- Execute the dummy tool and return its result to the model
- Record latency and success/failure for every run (JSONL)

## Usage

Configuration is read from environment variables only. Never commit API keys
or machine-specific settings.

```bash
export BENCH_BASE_URL=http://127.0.0.1:8080/v1
export BENCH_MODEL=your-model-id
export BENCH_API_KEY=...        # optional, if your server requires one

PYTHONPATH=src python3 -m local_llm_agent_bench chat "Hello!"
PYTHONPATH=src python3 -m local_llm_agent_bench tool "What is 2 + 3? Use a tool."
PYTHONPATH=src python3 -m local_llm_agent_bench repl
```

`repl` is an interactive mode: conversation history is kept across turns,
dummy tools are available (disable with `--no-tools`), and typing `exit`
(or Ctrl-D) quits.

Each run appends one JSON line to `results/runs.jsonl`
(override with `BENCH_RESULTS`).

## Verified on real hardware

First real-hardware run (2026-12-12), against a local Strata server:

- Model: `inkling-2-mini-sq-20`, context length 131072
- Unit tests: 4 passed
- Plain chat: 3.682s, 0 tool executions
- Tool calling: 4.989s, 1 tool execution, correct answer (123 + 456 = 579)

No server or firewall configuration changes were needed.

## Tests

```bash
python3 -m unittest discover tests
```

Tests use an in-process fake transport; no server and no network needed.

## Notes

- The client does not follow HTTP redirects and ignores proxy environment
  variables, so it only talks to the configured base URL.
- Unknown tools and invalid tool arguments are never executed; the error is
  reported back to the model instead.
- Tool executions are capped per task (default 10).
