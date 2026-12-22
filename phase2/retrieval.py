"""Exhaustive cosine ranking over the authorized facts."""

import re
import time

import numpy as np

from .encoder import tokens
from .store import norm, render


def query_text(question, previous=(), mode="C"):
    """Construct one of four retrieval queries without invoking an LLM."""
    if mode == "A":
        return question
    if mode == "B":
        return str([*previous[-2:], question])
    if mode == "C":
        if previous and re.search(
            r"\b(it|that|this|its|there)\b|它|那个|这个|之前呢", question, re.I
        ):
            return previous[-2 if len(previous) > 1 else -1][:160] + " " + question
        return question
    if mode == "D":
        return (
            re.sub(
                r"(?i)\b(what|is|my|which|the|do|please|current|i|use)\b|[?？]|我的|请问|是什么",
                " ",
                question,
            ).strip()
            or question
        )
    raise ValueError("unknown query mode")


def select(rows, query_vector, k=3, threshold=0.32, budget=180, dedup=True):
    """Score every authorized row before applying limits."""
    if k < 1 or budget < 0:
        raise ValueError("bad retrieval limits")
    candidates = []
    for row in rows:
        r = row.copy()
        v = np.frombuffer(r.pop("embedding"), dtype="<f4")
        r["score"] = float(v @ query_vector)
        candidates.append(r)
    candidates.sort(key=lambda r: (-r["score"], -r["version"], r["memory_id"]))
    chosen = []
    context = ""
    seen = set()
    for r in candidates:
        text = render(r)
        new = (context + "\n" + text).strip()
        if r["score"] < threshold:
            reason = "threshold"
        elif dedup and norm(text) in seen:
            reason = "duplicate"
        elif len(chosen) >= k:
            reason = "top_k"
        elif tokens(new) > budget:
            reason = "budget"
        else:
            chosen.append(r)
            seen.add(norm(text))
            context = new
            reason = "selected"
        r["reason"] = reason
    return dict(
        candidates=candidates, selected=chosen, context=context, tokens=tokens(context)
    )


def retrieve(store, s, question, *, previous=(), mode="C", history=False, **limits):
    """Filter by scope and lifecycle before ranking any vectors."""
    start = time.perf_counter()
    query = query_text(question, previous, mode)
    local = store.rows(s, history=history, vectors=True)
    keys = {(r["entity"], r["attribute"]) for r in local}
    glob = store.rows(s, history=history, global_pref=True, vectors=True)
    rows = [*local, *(r for r in glob if (r["entity"], r["attribute"]) not in keys)]
    if history:
        rows = [r for r in rows if r["status"] == "superseded"]
    if any(r["model"] != store.encoder.name for r in rows):
        raise ValueError("reindex required")
    result = select(
        rows, np.asarray(store.encoder.embed_query(query), dtype="<f4"), **limits
    )
    return dict(
        question=question,
        query=query,
        history=history,
        mode=mode,
        scope=s.key,
        ms=1000 * (time.perf_counter() - start),
        **result,
    )
