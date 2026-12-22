"""Append-only run directories, frozen inputs, UTF-8 traces."""

import hashlib
import json
import platform
import re
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from phase2.encoder import MODEL, ROOT

P = ROOT / "phase3"
DIGEST = {
    "accept.jsonl": "e5899d46316656c3a1fb85b21e3e932e6f7664c4f50df56b52e08216e5a8d8a4",
    "density.jsonl": "5fc71238ee5847819ce2ee84235c1c31ae0153289a3c9794e816c0be59e19a01",
    "protocol.json": "01d2016f218deea0f00c0d6871e480927c10fc29a974208c240f31144efc67e1",
}


def frozen(name):
    """Check the exact LF-normalized data before an acceptance run."""
    text = (P / "frozen" / name).read_text(encoding="utf8")
    if hashlib.sha256(text.encode()).hexdigest() != DIGEST[name]:
        raise ValueError("changed frozen input")
    return (
        list(map(json.loads, text.splitlines()))
        if name.endswith(".jsonl")
        else json.loads(text)
    )


def dump(path, data):
    """Write a new result only."""
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def emit(file, **data):
    """Flush each row, including failures."""
    print(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        file=file,
        flush=True,
    )


@contextmanager
def run():
    """Refuse to reuse a run identifier."""
    name = sys.argv[-1]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("supply a fresh run ID")
    out = P / "runs" / name
    out.mkdir(parents=True, exist_ok=False)
    dump(
        out / "run.json",
        dict(
            command=sys.argv,
            python=platform.python_version(),
            packages={
                k: version(k)
                for k in (
                    "langgraph",
                    "onnxruntime",
                    "numpy",
                    "tiktoken",
                    "langchain-core",
                )
            },
            model=MODEL,
            frozen=DIGEST,
        ),
    )
    with tempfile.TemporaryDirectory(dir=ROOT / ".local", prefix=name) as tmp:
        yield out, Path(tmp)
