"""Parse the user's positive assertion independently of the tool arguments."""

import re
import unicodedata
from dataclasses import dataclass

from phase2.agent import Change
from phase2.store import Scope, norm


@dataclass(frozen=True)
class Intent:
    """A host authorization, not a substitute for a native tool call."""

    op: str
    key: tuple = ()
    value: str = ""
    old: str = ""
    reason: str = ""


STRONG = {"ADD", "UPDATE", "DELETE"}
TRANSLATIONS = {
    "后端": "backend",
    "前端": "frontend",
    "框架": "framework",
    "编辑器": "editor",
    "名称": "name",
    "语言": "language",
    "部署": "deploy",
    "数据库": "database",
    "区域": "region",
    "章节": "chapter",
    "学习": "study",
    "平台": "platform",
    "引擎": "engine",
    "进度": "progress",
}
SINGLE = {
    "editor": ("editor", "name"),
    "编辑器": ("编辑器", "名称"),
    "database": ("database", "engine"),
    "数据库": ("数据库", "引擎"),
}
ZH_FIELDS = (
    "技术栈",
    "数据库",
    "框架",
    "语言",
    "章节",
    "平台",
    "区域",
    "引擎",
    "偏好",
    "名称",
    "版本",
    "工具",
    "字体",
    "主题",
    "弱项",
    "颜色",
    "频率",
    "进度",
)
UNDECIDED = r"\b(?:plan(?:s|ning|ned)?|maybe|may|might|perhaps|considering|undecided|possibly|will|tomorrow|next month|not yet|haven't decided)\b|计划|打算|将来|下个月|还没|尚未|没有决定|可能|考虑|准备|暂不|是否"
CANCEL = r"^(?:(?:please )?(?:do not|don't|never)\s+(?:save|remember|record|store|update)|(?:请)?(?:别|不要|不用|不必)(?:记|记录|保存|更新))"
VALUE_RE = r"[\w+#.][\w+#.\-]*(?: [\w+#.][\w+#.\-]*){0,5}"


def key_of(raw):
    """Only accept a unique, complete subject/property span."""
    raw = norm(raw)
    if raw in SINGLE:
        return SINGLE[raw]
    if re.search(
        r"\b(and|or|not|from|to|is|will|was)\b|或|以及|、|不是|以前|之前", raw
    ):
        return ()
    if re.fullmatch(r"[\w.-]+ [\w.-]+", raw):
        return tuple(raw.split())
    if re.fullmatch(r"[\w.-]+ [\w.-]+ [\w.-]+", raw):
        return tuple(raw.rsplit(" ", 1))
    for suffix in ZH_FIELDS:
        if (
            raw.endswith(suffix)
            and len(raw) > len(suffix)
            and re.fullmatch(r"[\w.-]+", raw)
        ):
            return (raw[: -len(suffix)], suffix)
    return ()


def valid_value(v):
    """Reject unresolved alternatives, negation, conjunctions and clause fragments."""
    return bool(
        re.fullmatch(VALUE_RE, v)
        and not re.search(
            r"\b(?:not|no|or|nor|and|except|instead|but|rather|from|to|is|was|using|without|either|never|then|now|formerly|previously)\b|不是|不再|不用|并非|或|还是|以及|改成|换成|更新成|迁移|原来|现在|以前|之前",
            v,
            re.I,
        )
    )


def parse(q, focus=()):
    """Parse a bounded bilingual grammar; ambiguous statements never authorize SQL."""
    q = " ".join(unicodedata.normalize("NFKC", q).split()).rstrip(".。!")
    if re.search(CANCEL, q, re.I):
        return Intent("HOLD", reason="negative consent or tentative statement")
    explicit = re.match(
        r"^(?:please )?(remember|save|update|correct|change|forget|delete)\b|^(?:请)?(记住|保存|更新|删除|忘记|把)",
        q,
        re.I,
    )
    if (
        "?" in q
        or q.endswith(("吗", "么", "呢"))
        or re.search(
            r"什么|哪个|哪种|多少|为何|怎么|\b(?:what|which|whether|why|who|how)\b",
            q,
            re.I,
        )
    ):
        return Intent("HOLD" if explicit else "READ", reason="question")
    if re.search(UNDECIDED, q, re.I):
        return Intent("HOLD", reason="tentative statement")
    unclear = Intent(
        "CLARIFY", reason="need a unique current fact or explicit correction"
    )

    def assertion(op, k, v="", old=""):
        key = key_of(k) if isinstance(k, str) else k
        if not key:
            return unclear
        if op == "DELETE":
            return Intent(op, key)
        v = v.strip()
        pieces = re.split(r"\s*,\s*(?:not\b|而非|不是|并非)\s*", v, flags=re.I)
        if len(pieces) > 2 or not all(valid_value(x) for x in pieces):
            return unclear
        if len(pieces) == 2 and norm(pieces[0]) == norm(pieces[1]):
            return unclear
        if old and (not valid_value(old) or norm(old) == norm(pieces[0])):
            return unclear
        return Intent(op, key, pieces[0], old)

    def match(pattern):
        return re.fullmatch(pattern, q, re.I)

    if m := match(
        r"(?:please )?(?:delete|forget) (?:my )?(.+)|(?:请)?(?:忘记|删除)(?:我的)?(.+)"
    ):
        return assertion("DELETE", m[1] or m[2])
    if m := match(
        r"(?:please )?(?:update|correct|change) (?:my )?(.+?)(?: from (.+?))? to (.+)"
    ):
        return assertion("UPDATE", m[1], m[3], m[2] or "")
    if m := match(
        r"(?:请)?(?:把|将)(?:我的)?(.+?)从\s*(.+?)\s*(?:更新|改|换|迁移)(?:为|成|到)(?:了)?\s*(.+)"
    ):
        return assertion("UPDATE", m[1], m[3], m[2])
    if m := match(r"(?:请)?(?:更新|更正|修改)(?:我的)?(.+?)(?:为|成|到)\s*(.+)"):
        return assertion("UPDATE", m[1], m[2])
    if m := match(r"(?:please )?remember: i use (.+?) for (.+)"):
        return assertion("ADD", m[2], m[1])
    if m := match(r"(?:(?:please )?(?:remember|save) (?:that )?)?my (.+?) is (.+)"):
        return assertion("ADD", m[1], m[2])
    if m := match(r"我的(.+?)已经从\s*(.+?)\s*迁移到(?:了)?\s*(.+)"):
        return assertion("UPDATE", key_of(m[1]) or (norm(m[1]), "使用"), m[3], m[2])
    if m := match(r"(?:请)?(?:记住|保存)?我的(.+?)(?:使用|用的是|是)\s*(.+)"):
        return assertion(
            "ADD", key_of(m[1]) or ((norm(m[1]), "使用") if "使用" in q else ()), m[2]
        )
    if m := match(r"我用的是\s*(.+)"):
        return assertion("ADD", focus[0] if len(focus) == 1 else (), m[1])
    if m := match(r"我以前使用\s*(.+?)\s*,\s*现在(?:已经)?(?:换成|改用)(?:了)?\s*(.+)"):
        return assertion("UPDATE", focus[0] if len(focus) == 1 else (), m[2], m[1])
    return unclear if explicit else Intent("READ")


def authorize(db, s, intent):
    """Bind corrections to the currently observed scoped UUID and version."""
    if not isinstance(s, Scope):
        raise TypeError("scope")
    if intent.op not in STRONG:
        return intent, None
    target = next(
        (r for r in db.rows(s) if (r["entity"], r["attribute"]) == intent.key), None
    )
    if intent.op == "ADD" and target and norm(target["content"]) != norm(intent.value):
        return Intent("CLARIFY", reason="existing fact, confirm UPDATE"), None
    if intent.op != "ADD" and (
        not target or (intent.old and norm(intent.old) != norm(target["content"]))
    ):
        return Intent("CLARIFY", reason="missing fact or wrong previous value"), None
    return intent, target


def execute(db, s, grant, prior, call, ticket):
    """Reject value substitutions even when the proposed substring is present."""
    if (
        not isinstance(s, Scope)
        or grant.op not in STRONG
        or call.get("name") != "Change"
    ):
        raise ValueError("unauthorized tool")
    a = Change.model_validate(call["args"], strict=True)
    if a.operation != grant.op:
        raise ValueError("operation mismatch")
    if norm(a.value) != norm(grant.value):
        raise ValueError(
            "expected complete positive destination, no old or excluded values"
        )
    e, p = grant.key
    fields = (norm(a.entity), norm(a.attribute))
    if fields != grant.key:
        entities = {e, TRANSLATIONS.get(e, e)}
        props = {p, TRANSLATIONS.get(p, p)}
        full = {x + " " + y for x in entities for y in props}
        if fields[0] not in entities | full or fields[1] not in props | full:
            raise ValueError(
                "copy subject and property separately in the original language"
            )
    kwargs = (
        {}
        if not prior
        else dict(
            memory_id=prior["memory_id"],
            expected_version=prior["version"],
            kind=prior["memory_type"],
        )
    )
    receipt = db.change(s, grant.op, e, p, grant.value, ticket=ticket, **kwargs)
    return dict(
        **receipt,
        normalized=fields != grant.key
        or (a.entity, a.attribute, a.value) != (e, p, grant.value),
    )
