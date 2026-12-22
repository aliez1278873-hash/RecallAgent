"""Rank subjects first; traverse version chains only after choosing the subject."""

import re
import time
from dataclasses import dataclass, replace

import numpy as np

from phase2.encoder import tokens
from phase2.store import norm, render


@dataclass(frozen=True)
class Policy:
    """Small additive boosts on unit-normalized cosine, with independent switches."""

    entity: float = 0.27
    attribute: float = 0.18
    keyword: float = 0.14
    temporal: bool = True
    dynamic: bool = True
    focus: bool = True
    threshold: float = 0.32
    gap: float = 0.065


FINAL = Policy()
POLICIES = {
    "C": replace(FINAL, temporal=False, dynamic=False, focus=False),
    "D": replace(FINAL, dynamic=False, focus=False),
    "E": replace(FINAL, focus=False),
    "F": FINAL,
    "no_entity": replace(FINAL, entity=0),
    "no_attribute": replace(FINAL, attribute=0),
    "no_keyword": replace(FINAL, keyword=0),
    "no_gap": replace(FINAL, gap=1.5),
    "fixed_one": replace(FINAL, gap=-1),
}
ALIASES = {
    "backend": ("后端", "server side"),
    "frontend": ("前端", "client side"),
    "framework": ("框架",),
    "editor": ("编辑器", "ide"),
    "database": ("数据库", "db"),
    "build": ("compile", "compiles", "compiler", "packaging", "编译", "构建"),
    "cache": ("caching", "cached", "缓存"),
    "deploy": ("deployment", "deployed", "部署"),
    "language": ("语言",),
    "notifications": ("alerts", "通知"),
    "repository": ("git", "repositories", "仓库"),
    "source control": ("git", "repositories", "版本控制"),
    "backup": ("backed up", "备份"),
    "弱项": ("薄弱", "weakness"),
    "章节": ("chapter",),
    "platform": ("平台",),
    "字体": ("font",),
    "color": ("颜色",),
    "time": ("时间",),
    "region": ("区域",),
    "engine": ("引擎",),
}
for label, forms in list(ALIASES.items()):
    for form in forms:
        ALIASES.setdefault(form, (label,))


def contains(text, term):
    """Match complete word spans and CJK labels."""
    if not term.isascii():
        return term in text
    return bool(
        re.search(r"(?<![a-z0-9_])" + re.escape(term) + r"s?(?![a-z0-9_])", text)
    )


def temporal(q):
    """Classify requested relation, without deriving an event date from write time."""
    q = norm(q)
    if re.search(
        r"another project|other project|另外一个项目|另一个项目|那时候|当时|哪天|何时|什么时候|when did|as of|\b(?:19|20)\d\d年?|\d{4}年",
        q,
    ):
        return "AMBIGUOUS"
    if re.search(
        r"完整历史|历程|哪些变化|变化过程|演变|所有版本|\bhistory\b|timeline|all versions|changed over time",
        q,
    ):
        return "HISTORY"
    if re.search(
        r"区别|对比|比较|compare|difference|versus|\bvs\b|previous and current|current and previous|之前和现在|现在和之前",
        q,
    ):
        return "COMPARE"
    if re.search(
        r"最开始|最初|起初|一开始|最早|\b(earliest|first|initial|original|originally)\b",
        q,
    ):
        return "EARLIEST"
    last = re.split(r"[,，。;；]", q)[-1]
    if re.search(r"现在|目前|当前|\b(now|current|currently)\b", last) and not re.search(
        r"之前|以前|previous", last
    ):
        return "CURRENT"
    if re.search(
        r"之前|上一个|上次|上个|原来|以前|过去|\b(previous|previously|prior|last time|before|formerly|old)\b",
        q,
    ):
        if re.search(r"现在|目前|当前|\bnow\b", q) and not re.search(
            r"以前.*现在|之前.*现在|before.*now", q
        ):
            return "AMBIGUOUS"
        return "CURRENT" if re.search("现在|目前|当前|\\bnow\\b", q) else "PREVIOUS"
    return "CURRENT"


def resolve(q, focus, policy):
    """Resolve only a single live subject from the current session."""
    t = (
        temporal(q)
        if policy.temporal
        else (
            "PREVIOUS"
            if re.search(
                r"\b(previous|previously|formerly|before|old)\b|以前|之前|原来|过去",
                q,
                re.I,
            )
            else "CURRENT"
        )
    )
    why = bool(re.search(r"why|reason|原因|为什么|为何", q, re.I))
    multi = bool(re.search(r"\band\b|分别|和|以及|、", q, re.I)) and t == "CURRENT"
    if (
        policy.focus
        and re.search(
            r"它|这个|那个|之前呢|后来|\b(it|its|that one|this one)\b", q, re.I
        )
        and not re.search(r"项目|project", q, re.I)
    ):
        if len(focus) == 1 and not why:
            return " ".join(focus[0]), t, False, why, focus[0]
        if (
            not focus
            and not why
            and not re.search("框架|数据库|editor|framework", q, re.I)
        ):
            t = "AMBIGUOUS"
    query = (
        re.split(r"[,，]", q)[-1]
        if t == "CURRENT" and re.search("之前|以前|before", q, re.I)
        else q
    )
    return query, t, multi, why, None


def features(row, q):
    """Compute exact field coverage and normalized lexical matching."""
    e, a = row["entity"], row["attribute"]
    exact_e = float(contains(q, e))
    exact_a = float(contains(q, a))
    terms = set([e, a, *e.split(), *a.split()])
    aliases = [w for k in terms for w in ALIASES.get(k, ())]
    lexical = max(
        float(any(contains(q, k) for k in aliases)),
        sum(contains(q, k) for k in terms) / len(terms),
    )
    return exact_e, exact_a, lexical


def versions(group, t):
    """Choose a chronological slice independent of historical vector similarity."""
    if t == "HISTORY":
        return group
    if t == "COMPARE":
        return group[-2:] if len(group) > 1 else []
    if t == "EARLIEST":
        return group[:1]
    if t == "PREVIOUS":
        return group[-2:-1]
    if t == "CURRENT":
        return group[-1:]
    return []


def search(db, s, q, *, focus=(), policy=FINAL, budget=180, limit=3):
    """Return complete search evidence, including every exclusion and packed token."""
    start = time.perf_counter()
    query, t, multi, why, anchor = resolve(q, focus, policy)
    rows = db.rows(s, history=True, vectors=True)
    keys = {(r["entity"], r["attribute"]) for r in rows}
    rows.extend(
        r
        for r in db.rows(s, history=True, global_pref=True, vectors=True)
        if (r["entity"], r["attribute"]) not in keys
    )
    # An explicitly quoted former value may identify a chain, never its current value.
    if policy.focus and t == "CURRENT" and query != q and not anchor:
        preamble = re.split(r"[,，]", q)[0]
        keys = {
            (r["entity"], r["attribute"])
            for r in rows
            if r["status"] == "superseded"
            and contains(norm(preamble), norm(r["content"]))
        }
        if len(keys) == 1 and re.fullmatch(
            r"(?:现在|目前|当前)(?:用的)?(?:是)?什么[？?]?", query.strip()
        ):
            anchor = next(iter(keys))
            query = " ".join(anchor)
        elif len(keys) > 1 and re.fullmatch(
            r"(?:现在|目前|当前)(?:用的)?(?:是)?什么[？?]?", query.strip()
        ):
            t = "AMBIGUOUS"
    vec = np.asarray(db.encoder.embed_query(query), dtype="<f4")
    groups = {}
    qn = norm(query)
    for row in rows:
        if row["model"] != db.encoder.name:
            raise ValueError("reindex required")
        cosine = float(np.frombuffer(row.pop("embedding"), dtype="<f4") @ vec)
        e, a, k = features(row, qn)
        score = cosine + policy.entity * e + policy.attribute * a + policy.keyword * k
        row.update(
            cosine=cosine,
            entity_score=e,
            attribute_score=a,
            keyword=k,
            score=score,
            temporal=t,
            reason="version",
            injected=False,
        )
        groups.setdefault(row["memory_id"], []).append(row)
    ranked = []
    for group in groups.values():
        group.sort(key=lambda r: r["version"])
        current = group[-1]
        for row in group:
            row["distance"] = current["version"] - row["version"]
            row["subject_score"] = current["score"]
        chosen = (
            versions(group, t) if policy.temporal or t != "PREVIOUS" else group[:-1]
        )
        for row in chosen:
            if (row["memory_type"] == "plan") != bool(
                re.search(r"\b(plan|planned|proposed)\b|计划|拟定", qn)
            ):
                row["reason"] = "plan"
            elif (
                why
                and policy.focus
                and not re.search(r"reason|原因|理由", row["attribute"])
            ):
                row["reason"] = "missing_cause"
            elif anchor and (row["entity"], row["attribute"]) != anchor:
                row["reason"] = "different_focus"
            else:
                row["reason"] = "eligible"
        if not chosen or not all(r["reason"] == "eligible" for r in chosen):
            continue
        if not policy.temporal and t == "PREVIOUS":
            for row in chosen:
                ranked.append((row["score"], [row]))
        else:
            ranked.append((current["score"], chosen))
    ranked.sort(
        key=lambda pair: (-pair[0], pair[1][0]["entity"], pair[1][0]["attribute"])
    )
    context = ""
    selected = []
    seen = set()
    best = ranked[0][0] if ranked else 0
    for position, (score, chunk) in enumerate(ranked):
        for row in chunk:
            row["rank_score"] = score
        first = chunk[0]
        relation = t in ("HISTORY", "COMPARE")
        block = "\n".join(render(r) for r in chunk)
        new = (context + "\n" + block).strip()
        if score < policy.threshold and not anchor:
            reason = "threshold"
        elif (
            policy.dynamic
            and position
            and not multi
            and (relation or best - score > policy.gap)
        ):
            reason = "gap"
        elif (
            policy.dynamic
            and multi
            and position
            and not (
                first["entity_score"] or first["attribute_score"] or first["keyword"]
            )
        ):
            reason = "unmatched_set"
        elif position >= limit:
            reason = "top_k"
        elif norm(block) in seen:
            reason = "duplicate"
        elif tokens(new) > budget:
            reason = "budget"
        else:
            context = new
            reason = "selected"
            seen.add(norm(block))
            selected.extend(chunk)
        for r in chunk:
            r.update(reason=reason, injected=reason == "selected")
    for row in rows:
        row.setdefault("rank_score", row["subject_score"])
    rows.sort(key=lambda r: -r["rank_score"])
    return dict(
        question=q,
        scope=s.key,
        query=query,
        time=t,
        anchor=anchor,
        multi=multi,
        why=why,
        candidates=rows,
        selected=selected,
        context=context,
        tokens=tokens(context),
        ms=1000 * (time.perf_counter() - start),
    )
