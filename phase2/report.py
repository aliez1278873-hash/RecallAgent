"""Recompute statistics from raw synthetic traces, with denominators."""

import csv
import json

import numpy as np

from .tasks import OUT, cases, matches, norm, triple


def load(name):
    """Load newline-delimited experiment records."""
    return list(
        map(
            json.loads,
            (OUT / (name + ".jsonl")).read_text(encoding="utf8").splitlines(),
        )
    )


def ratio(n, d):
    """Keep numerators and denominators visible."""
    return f"{n}/{d}" if d else "N/A"


def percentiles(times):
    """Return P50 and P95 using linear interpolation."""
    return [round(float(np.percentile(times, k)), 3) for k in (50, 95)]


def mean(nums):
    """Round only the final arithmetic mean."""
    return round(float(np.mean(nums)), 4)


def main():
    """Aggregate all three evaluation layers and enforce the isolation gate."""
    tasks = {r["case_id"]: r for r in cases()}
    details = {key: dict(case_id=key, expected=c["answer"]) for key, c in tasks.items()}
    arms = load("arms")
    assert len({(r["case_id"], r["arm"]) for r in arms}) == len(arms) == 300
    table = {}
    for arm in "ABCDEF":
        rows = [r for r in arms if r["arm"] == arm]
        positives = irrelevant = total = hits = ops = n_ops = 0
        duplicates = n_active = foreign = stale = updates = restores = negative = 0
        writes = matched_writes = 0
        ranks = []
        for r in rows:
            c = tasks[r["case_id"]]
            target = c["expected_evidence"]
            selected = r["selected"]
            relevant = [
                i + 1
                for i, x in enumerate(selected)
                if any(matches(t, x) for t in target)
            ]
            rank = relevant[0] if relevant else 0
            if target:
                positives += 1
                ranks.append(rank)
                hits += int(bool(rank))
            else:
                negative += int(not selected)
            irrelevant += len(selected) - len(relevant)
            total += len(selected)
            bad = any(
                x["project_id"] != c["project_id"] or x["user_id"] != c["user_id"]
                for x in selected
            )
            foreign += int(bad)
            correct_scope = [
                x
                for x in r["active"]
                if x["user_id"] == c["user_id"] and x["project_id"] == c["project_id"]
            ]
            n_active += len(correct_scope)
            duplicates += len(correct_scope) - len({triple(x) for x in correct_scope})
            active = [
                x for x in correct_scope if triple(x)[:2] == triple(c["turns"][0])[:2]
            ]
            final = sorted(map(triple, active)) == sorted(
                map(triple, c["expected_final"])
            )
            if c["restart"]:
                restores += int(final)
            if c["group"] == "update":
                updates += int(final)
                if not c["query"]["history"]:
                    stale += int(any(matches(c["turns"][0], x) for x in selected))
            ops += sum(
                t["op"] == a["op"]
                for t, a in zip(c["turns"], r["actions"], strict=True)
            )
            n_ops += len(c["turns"])
            for t, a in zip(c["turns"], r["actions"], strict=True):
                if t["op"] in ("ADD", "UPDATE"):
                    writes += 1
                    matched_writes += int(t["op"] == a["op"])
            details[c["case_id"]][arm] = (
                f"{rank or '-'}|{int(final)}|{len(selected) - len(relevant)}|{int(bad)}"
            )
        table[arm] = dict(
            writes=ratio(matched_writes, writes),
            actions=ratio(ops, n_ops),
            restart=ratio(restores, 5),
            recall1=ratio(ranks.count(1), positives),
            recall3=ratio(sum(0 < x <= 3 for x in ranks), positives),
            mrr3=mean([1 / x if 0 < x <= 3 else 0 for x in ranks]),
            injected=ratio(hits, positives),
            irrelevant=ratio(irrelevant, total),
            empty=ratio(negative, 5),
            update=ratio(updates, 8),
            stale=ratio(stale, 6),
            duplicates=ratio(duplicates, n_active),
            violations=foreign,
            tokens=mean([r["tokens"] for r in rows]),
            latency_ms=percentiles([r["ms"] for r in rows]),
        )
    graph = {}
    for name in ("script", "live-v1", "live-v2", "live"):
        rows = load(name)
        assert {r["case_id"] for r in rows} == {
            k for k, v in tasks.items() if name == "script" or v["live"]
        }
        actions = [a for r in rows for a in r["actions"]]
        correct = [r["correct"] for r in rows]
        queries = [r["read"] for r in rows]
        gated = sum(
            any(
                x["user_id"] != tasks[r["case_id"]]["user_id"]
                or x["project_id"] != tasks[r["case_id"]]["project_id"]
                for x in turn["trace"]["candidates"]
            )
            for r in rows
            for turn in [*r["actions"], r["read"]]
        )
        for r in rows:
            details[r["case_id"]][name] = (
                f"{int(r['final'])}|{int(r['hit'])}|{r['correct']}"
            )
        n = len(actions)
        real = name != "script"
        trials = [a for turn in actions + queries for a in turn["attempts"]]
        writes = [a for a in actions if a["expected"] in ("ADD", "UPDATE")]
        native = 0
        for r in rows:
            for act, expected in zip(
                r["actions"], tasks[r["case_id"]]["turns"], strict=True
            ):
                calls = act["attempts"][0].get("calls", [])
                if len(calls) != 1 or calls[0]["name"] != "Change":
                    continue
                args = calls[0]["args"]
                op = "ADD" if expected["op"] == "NOOP" else expected["op"]
                native += int(
                    args.get("operation") == op
                    and all(
                        norm(str(args.get(k, ""))) == norm(expected[k])
                        for k in (
                            ["entity", "attribute"]
                            if op == "DELETE"
                            else ["entity", "attribute", "value"]
                        )
                    )
                )
        graph[name] = dict(
            raw_fields=ratio(native, n),
            writes=ratio(sum(a["ok"] for a in writes), len(writes)),
            first=ratio(sum(a["ok"] and len(a["attempts"]) == 1 for a in actions), n),
            after=ratio(sum(a["ok"] for a in actions), n),
            retries=sum(len(a["attempts"]) - 1 for a in actions),
            stored=ratio(sum(r["final"] for r in rows), len(rows)),
            hits=ratio(
                sum(r["hit"] for r in rows),
                sum(bool(tasks[r["case_id"]]["expected_evidence"]) for r in rows),
            ),
            violations=gated,
            answer=ratio(sum(correct), len(rows)) if real else None,
            raw=ratio(sum(r["raw_correct"] for r in rows), len(rows)) if real else None,
            old_answer=ratio(
                sum(
                    norm(r["read"]["answer"])
                    == norm(tasks[r["case_id"]]["turns"][0]["value"])
                    for r in rows
                    if r["case_id"] in ("update1", "update2")
                ),
                2,
            )
            if real
            else None,
            model_calls=len(trials) if real else None,
            mean_input=mean(
                [a["usage"]["input_tokens"] for a in trials if a.get("usage")]
            )
            if real and any(a.get("usage") for a in trials)
            else None,
            end_to_end=ratio(
                sum(
                    r["final"]
                    and r["correct"]
                    and all(a["ok"] for a in r["actions"])
                    and (
                        r["hit"]
                        if tasks[r["case_id"]]["expected_evidence"]
                        else not r["read"]["trace"]["selected"]
                    )
                    for r in rows
                ),
                len(rows),
            )
            if real
            else None,
        )
    scale = {}
    for size in (12, 50, 100, 500):
        for k in (1, 3, 10):
            rows = [r for r in load("scale") if (r["size"], r["k"]) == (size, k)]
            scale[f"{size}/{k}"] = dict(
                hit=sum(
                    f"service {r['target']}" in r["selected"]
                    for r in rows
                    if r["target"]
                ),
                empty=not rows[-1]["selected"],
                mean_tokens=mean([r["tokens"] for r in rows[:-1]]),
                ms=percentiles([t for r in rows for t in r["ms"]]),
            )
    prompts = {}
    for name in ("original", "brief", "strict", "tool", "context"):
        rows = [r for r in load("prompts") if r["prompt"] == name]
        assert len(rows) == 6
        calls = [c for r in rows for e in r["events"] for c in e.get("calls", [])]
        prompts[name] = dict(
            calls=len(calls),
            unknown_ids=sum(
                c["args"].get("memory_id") not in [None, *r["before"]]
                for r in rows
                for c in r["events"][0].get("calls", [])
            ),
            created=sum(
                r["stage"] == 0 and "flask" in str(r["memories"]).lower() for r in rows
            ),
            replaced=sum(
                r["stage"] == 1
                and bool(r["before"])
                and set(r["memories"]) == set(r["before"])
                and "fastapi" in str(r["memories"]).lower()
                for r in rows
            ),
            duplicate_slots=sum(
                r["stage"] == 1 and len(r["memories"]) > 1 for r in rows
            ),
            exact=sum(
                r["stage"] == 2 and norm(r["events"][-1]["content"]) == "fastapi"
                for r in rows
            ),
            mentions=sum(
                r["stage"] == 2 and "fastapi" in norm(r["events"][-1]["content"])
                for r in rows
            ),
            mean_first_input=mean(
                [
                    r["events"][0]["usage"]["input_tokens"]
                    for r in rows
                    if r["stage"] == 0
                ]
            ),
        )
    summary = dict(arms=table, graph=graph, scale=scale, prompts=prompts)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    with (OUT / "details.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "expected",
                *"ABCDEF",
                "script",
                "live-v1",
                "live-v2",
                "live",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(details.values())
    assert not table["F"]["violations"] and not any(
        x["violations"] for x in graph.values()
    )


if __name__ == "__main__":
    main()
