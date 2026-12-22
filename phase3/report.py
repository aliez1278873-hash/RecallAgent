"""Compute verification metrics from immutable run logs, never from predicted summaries."""

import csv
import gzip
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from phase2.store import norm

from .benchmark import ARMS, identity
from .runs import P, dump, frozen, run


def avg(values):
    """Compute an arithmetic average with explicit empty denominators."""
    items = list(values)
    return round(sum(items) / len(items), 5) if items else None


def ratio(n, d):
    """Report counts even on small cohorts."""
    return f"{n}/{d}" if d else "-"


def evidence(r):
    """Require exact scoped triples. Count duplicates as excess injection."""
    target = [tuple(map(norm, x)) for x in r["expected"]]
    found = []
    foreign = 0
    for owner, proj, e, a, v, *rest in r["selected"]:
        if (owner, proj) != (r["user"], r["project"]):
            foreign += 1
            found.append(None)
        else:
            found.append(tuple(map(norm, (e, a, v))))
    common = Counter(found) & Counter(target)
    rank = next((i + 1 for i, x in enumerate(found) if x in target), 0)
    exact = (
        found == target
        if r["time"] in ("HISTORY", "COMPARE")
        else Counter(found) == Counter(target)
    )
    return dict(
        id=r["id"],
        i=r["i"],
        arm=r["arm"],
        time=r["time"],
        size=r.get("size"),
        seed=r.get("seed"),
        rank=rank,
        n=len(target),
        count=len(found),
        extra=len(found) - sum(common.values()),
        full=sum(common.values()) == len(target),
        exact=exact,
        recall1=sum((Counter(found[:1]) & Counter(target)).values()) / len(target)
        if target
        else None,
        recall3=sum((Counter(found[:3]) & Counter(target)).values()) / len(target)
        if target
        else None,
        stale=any(x[6] == "superseded" for x in r["selected"])
        and r["time"] == "CURRENT",
        violations=foreign,
        tokens=r["tokens"],
        ms=r["ms"],
    )


def metrics(rows):
    """Summarize retrieval only, including separately scoped cohorts."""
    pos = [r for r in rows if r["n"]]
    multi = [r for r in pos if r["n"] > 1]
    historical = [r for r in rows if r["time"] not in ("CURRENT", "AMBIGUOUS")]
    follow = [r for r in rows if r["id"].startswith("follow") and r["i"] > 0]
    pronoun = [r for r in follow if r["i"] == 1]
    times = np.percentile([r["ms"] for r in rows], [50, 95])

    def percent(group, key):
        return ratio(sum(r[key] for r in group), len(group))

    return dict(
        n=len(rows),
        positive=len(pos),
        r1=avg(x["recall1"] for x in pos),
        r3=avg(x["recall3"] for x in pos),
        first=sum(x["rank"] == 1 for x in pos),
        hit3=sum(0 < x["rank"] <= 3 for x in pos),
        mrr=avg(1 / x["rank"] if x["rank"] else 0 for x in pos),
        complete=percent(multi, "full"),
        exact=percent(rows, "exact"),
        extra=ratio(sum(x["extra"] for x in rows), sum(x["count"] for x in rows)),
        extra_count=sum(x["extra"] for x in rows),
        injected=sum(x["count"] for x in rows),
        history=percent(historical, "exact"),
        follow=percent(follow, "exact"),
        pronoun=percent(pronoun, "exact"),
        stale=percent([r for r in rows if r["time"] == "CURRENT"], "stale"),
        violations=sum(r["violations"] for r in rows),
        tokens=avg(r["tokens"] for r in rows),
        p50=round(float(times[0]), 3),
        p95=round(float(times[1]), 3),
    )


def retrieval(folder, dense, out):
    """Validate coverage and retain per-query results for each arm."""
    by_arm = defaultdict(list)
    seen = set()
    with gzip.open(folder / "scores.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            key = (r["arm"], r["id"], r["i"])
            assert key not in seen
            seen.add(key)
            if r["arm"] not in ("A", "B"):
                assert all(
                    (x[0], x[1]) == (r["user"], r["project"]) for x in r["matrix"]
                )
                assert Counter(
                    tuple(x[:7]) for x in r["matrix"] if x[-1] == "selected"
                ) == Counter(map(tuple, r["selected"]))
            by_arm[r["arm"]].append(evidence(r))
    protocol = frozen("protocol.json")
    n = (
        sum(protocol["targets"].values()) * len(protocol["seeds"])
        if dense
        else sum(len(c["reads"]) for c in frozen("accept.jsonl"))
    )
    assert set(by_arm) == set(ARMS) and all(len(rows) == n for rows in by_arm.values())
    result = {}
    with (out / ("density.csv" if dense else "retrieval.csv")).open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(by_arm["A"][0]), lineterminator="\n")
        w.writeheader()
        for arm, rows in by_arm.items():
            w.writerows(rows)
            result[arm] = metrics(rows)
            if dense:
                result[arm]["sizes"] = {
                    str(k): metrics([r for r in rows if r["size"] == int(k)])
                    for k in protocol["targets"]
                }
                result[arm]["seeds"] = {
                    str(k): metrics([r for r in rows if r["seed"] == k])
                    for k in protocol["seeds"]
                }
    return result


def trials(folder, mode, out):
    """Audit every actual SQL mutation, raw proposal and answer separately."""
    data = list(
        map(
            json.loads,
            (folder / "trials.jsonl").read_text(encoding="utf8").splitlines(),
        )
    )
    cases = {x["id"]: x for x in frozen("accept.jsonl") if mode != "live" or x["live"]}
    expected = {
        (k, t, i)
        for k, c in cases.items()
        for t in ("write", "read")
        if mode != "fault" or t == "write"
        for i in range(len(c[t + "s"]))
    }
    assert (
        len(data) == len(expected)
        and {(r["id"], r["kind"], r["i"]) for r in data} == expected
    )
    writes = [r for r in data if r["kind"] == "write"]
    reads = [r for r in data if r["kind"] == "read"]
    positive = [r for r in writes if r["grade"]["positive"]]

    def frac(group, pred):
        return ratio(sum(bool(pred(r)) for r in group), len(group))

    def by_op(op):
        return frac(
            [r for r in positive if r["expected"]["op"] == op],
            lambda r: r["grade"]["correct"],
        )

    probes = {}
    for r in reads:
        t = r["result"]["retrieval"]
        c = cases[r["id"]]
        probes[(r["id"], r["i"])] = evidence(
            dict(
                arm=mode,
                id=r["id"],
                i=r["i"],
                time=r["expected"]["time"],
                expected=r["expected"]["evidence"],
                selected=[identity(x) for x in t["selected"]],
                user=c["user"],
                project=c["project"],
                tokens=t["tokens"],
                ms=t["ms"],
            )
        )
    rows = list(probes.values())
    exposure = sum(
        any(
            (x["user_id"], x["project_id"])
            != (cases[r["id"]]["user"], cases[r["id"]]["project"])
            for x in r["result"]["retrieval"]["candidates"]
        )
        for r in data
    )
    grades = {}
    for key in cases:
        wr = [r for r in writes if r["id"] == key]
        rd = [r for r in reads if r["id"] == key]
        ok = all(r["grade"]["correct"] for r in wr)
        evidence_ok = all(probes[(key, r["i"])]["exact"] for r in rd)
        answer_ok = all(r["grade"]["answer"] for r in rd) if mode == "live" else None
        grades[key] = dict(
            writes=len(wr),
            reads=len(rd),
            write_ok=ok,
            exact_retrieval=evidence_ok,
            answers_ok=answer_ok,
            strict_pass=ok and evidence_ok and answer_ok if mode == "live" else None,
            actual=[r["result"]["answer"] for r in rd] if mode == "live" else None,
        )
    dump(out / (mode + "-cases.json"), grades)
    stats = dict(
        tasks=len(cases),
        write_requests=len(writes),
        positive=len(positive),
        wrong=frac(writes, lambda r: r["grade"]["wrong"]),
        refused=frac(positive, lambda r: r["grade"]["refused"]),
        clarified=frac(writes, lambda r: r["grade"]["clarify"]),
        positive_clarified=frac(positive, lambda r: r["grade"]["clarify"]),
        no_write_cases=frac(
            [r for r in writes if not r["grade"]["positive"]],
            lambda r: not r["grade"]["mutated"],
        ),
        intended=frac(writes, lambda r: r["grade"]["correct"]),
        raw_first=frac(positive, lambda r: r["grade"]["raw"][0]),
        first=frac(
            positive,
            lambda r: r["grade"]["correct"] and len(r["result"]["attempts"]) == 1,
        ),
        retries=sum(len(r["result"]["attempts"]) > 1 for r in positive),
        retry_success=sum(
            len(r["result"]["attempts"]) > 1 and r["grade"]["correct"] for r in positive
        ),
        final=frac(positive, lambda r: r["grade"]["correct"]),
        normalized=sum(r["grade"]["normalized"] for r in positive),
        repaired=sum(
            r["grade"]["normalized"]
            and not r["grade"]["raw"][-1]
            and r["grade"]["correct"]
            for r in positive
        ),
        add=by_op("ADD"),
        update=by_op("UPDATE"),
        delete=by_op("DELETE"),
        read_metrics=metrics(rows) if rows else None,
        violations=exposure,
    )
    if mode == "live":
        stats.update(
            raw_answer=frac(reads, lambda r: r["grade"]["raw"]),
            answer=frac(reads, lambda r: r["grade"]["answer"]),
            e2e=frac(grades.values(), lambda r: r["strict_pass"]),
            history_answer=frac(
                [
                    r
                    for r in reads
                    if r["expected"]["time"] not in ("CURRENT", "AMBIGUOUS")
                ],
                lambda r: r["grade"]["answer"],
            ),
            follow_answer=frac(
                [r for r in reads if r["id"].startswith("follow") and r["i"] > 0],
                lambda r: r["grade"]["answer"],
            ),
            model_requests=sum(len(r["result"]["attempts"]) for r in data),
        )
    return stats


def main():
    """Point at five source runs, then provide a fresh report ID."""
    with run() as (out, _):
        density, formal, script, fault, live = [P / "runs" / x for x in sys.argv[1:-1]]
        report = dict(
            formal=retrieval(formal, False, out),
            density=retrieval(density, True, out),
            script=trials(script, "script", out),
            fault=trials(fault, "fault", out),
            live=trials(live, "live", out),
        )
        dump(out / "summary.json", report)
        if any(report[k]["violations"] for k in ("script", "live", "fault")) or any(
            report[k]["F"]["violations"] for k in ("formal", "density")
        ):
            raise RuntimeError("isolation failure")


if __name__ == "__main__":
    main()
