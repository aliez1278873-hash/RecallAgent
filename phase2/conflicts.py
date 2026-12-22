"""Controlled conflict cases beyond the frozen set. No model-generated text."""

import json
import tempfile
from pathlib import Path

import numpy as np

from .encoder import MiniLM
from .store import Scope, Store
from .tasks import OUT


def run():
    """Contrast normalized key decisions with real semantic similarity."""
    e = MiniLM()
    with (
        tempfile.TemporaryDirectory(dir=".local") as tmp,
        (OUT / "conflicts.jsonl").open("w", encoding="utf8") as log,
    ):
        db = Store(Path(tmp) / "cases", e)
        for i, (project, attr, value, op) in enumerate(
            [
                ("Alpha", "framework", "Flask", "ADD"),
                ("Alpha", "framework", "Flask", "ADD"),
                ("Alpha", "framework", "ＦＬＡＳＫ", "ADD"),
                ("Alpha", "framework", "the Flask web framework", "ADD"),
                ("Alpha", "framework", "Flask 3.1", "UPDATE"),
                ("Beta", "framework", "Flask 3.1", "ADD"),
                ("Alpha", "proposed framework", "FastAPI", "ADD"),
                ("Alpha", "framework", "FastAPI", "UPDATE"),
                ("Alpha", "framework", "", "DELETE"),
            ]
        ):
            s = Scope("u", project, str(i))
            candidate = f"backend {attr}: {value}"
            similarity = (
                float(
                    np.dot(
                        e.embed_query("backend framework: Flask"),
                        e.embed_query(candidate),
                    )
                )
                if value
                else None
            )
            try:
                result = db.change(
                    s,
                    op,
                    "backend",
                    attr,
                    value,
                    kind="plan" if attr.startswith("proposed") else "fact",
                )
            except ValueError as exc:
                result = dict(error=str(exc))
            print(
                json.dumps(
                    dict(
                        project=project,
                        candidate=candidate,
                        similarity_to_first=similarity,
                        requested=op,
                        result=result,
                        history=db.rows(s, history=True),
                    ),
                    ensure_ascii=False,
                ),
                file=log,
            )


if __name__ == "__main__":
    run()
