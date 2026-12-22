# RecallAgent

[中文](README.md) · [Case results](phase3/runs/R14/live-cases.json) · [Tasks](phase3/frozen/accept.jsonl)

A project moved from Flask to FastAPI and then to Django. Ask which framework came immediately before Django and a similarity search might put Flask first. RecallAgent finds the right project and fact, then goes back one version.

This local CLI keeps facts across sessions, checks proposed tool arguments against the user’s request and prints a receipt for each operation.

## Change one fact

Start PowerShell in the project root on Windows x64 with AVX2 and [uv](https://docs.astral.sh/uv/). The two preparation scripts download and verify MiniLM, tokenizers, llama.cpp and Qwen3-1.7B Q8. Allow several GB. Inference runs on the local CPU.

~~~powershell
uv sync --frozen --python 3.12
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py -r phase2/requirements.txt
.\phase2\prepare.ps1
.\phase1\prepare.ps1
& $py -X utf8 -m phase3.local
~~~

~~~text
/switch demo Falcon one
Remember my backend framework is Flask.
/active
/switch demo Falcon two
Update my backend framework from Flask to FastAPI.
/versions
/switch demo Falcon three
What is my current backend framework?
What was my previous backend framework?
/switch demo Other three
/active
/exit
~~~

Check `receipt` and `/versions` after each write. If both succeed, a new conversation should distinguish the current framework (FastAPI) from the previous one (Flask). A fresh project should have no active facts. When a write fails, compare the model’s `attempts` with the tool receipt.

## How it works

- [The guard](phase3/guard.py) derives the permitted change from the user’s statement. Mentioning FastAPI does not authorize a write of the substring API.
- [SQLite storage](phase3/store.py) keeps fact versions scoped to a user and project. An update invalidates turns that relied on the old fact and keeps unrelated conversation history.
- [Retrieval](phase3/search.py) combines embeddings, fields and keywords to identify the fact. The question determines which versions to return. [The agent](phase3/agent.py) handles tool calls and receipts.

The database lives in `.local/phase3/recall.sqlite`. The operator controls identity directly. Use this in a trusted local environment only.

## What happens after retrieval?

| Experiment | Result | Scope |
| --- | --- | --- |
| [Fixed database](phase3/runs/R14/retrieval.csv) | 69/87 → 87/87 | B vs F. Every required fact, no extras |
| [Denser collections](phase3/runs/R14/density.csv) | 375/423 | Same match rule, F |
| [Invalid tool arguments](phase3/runs/R19/check.json) | 0 mutations in 54 trials | Injected faults |
| [Live Qwen3](phase3/runs/R14/summary.json) | 31 of 36 read answers correct | 24 of 29 cases passed end to end |

The first raw arguments were correct for 10 of 21 intended writes. Validation, normalization and a bounded retry brought successful writes to 17. Four still failed. The tasks use synthetic data, primarily developer preferences and project facts.

## Reproduce

~~~powershell
& $py -X utf8 -m pytest -q tests/unit_tests tests/phase1 tests/phase2 tests/phase3
& $py -X utf8 -m phase3.trials fault D10
& $py -X utf8 -m phase3.trials script D12
& $py -X utf8 -m phase3.trials live D13
~~~

The last three commands are optional. They exercise invalid calls, scripted calls and the local model. Use fresh run IDs and run one model server at a time. This repository includes the [frozen protocol](phase3/frozen), synthetic test fixtures and summary tables. Personal databases and model weights stay local.

## Credits

Built from LangChain’s [memory-agent](https://github.com/langchain-ai/memory-agent/tree/5f8da0882da30125ab1ad53f6f5e4c2c78a59c71). The [MIT license](LICENSE) and [original example](src/memory_agent) are included. The local runtime, persistent memory and guarded tool calls live in `phase1/`, `phase2/` and `phase3/` respectively.
