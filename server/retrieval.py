"""
Retrieval over two sources:
- cards (FTS5 over cards_fts)
- rulebook chunks (FTS5 over chunks_fts + vector over chunks_vec)

公开接口：
- search_cards(query)          关键词
- search_rules_keyword(query)  FTS5 chunks_fts
- search_rules_vector(query)   OpenAI embed → sqlite-vec
- search_rules_hybrid(query)   RRF 融合上两者
- retrieve_for_chat(query)     给 /chat 用的统一上下文构造器
"""
from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import jieba
import sqlite_vec
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")
JIEBA_DICT_PATH = ROOT / "store" / "jieba_userdict.txt"
EMBED_MODEL = "text-embedding-3-large"

if JIEBA_DICT_PATH.exists():
    jieba.load_userdict(str(JIEBA_DICT_PATH))

_FTS_SPECIAL = re.compile(r'["()*:^]')
_STOPWORDS = {
    "的", "了", "是", "在", "和", "也", "都", "把", "被", "对", "为",
    "什么", "怎么", "如何", "怎样", "为何", "为什么", "哪个", "哪些",
    "可以", "能否", "能不能", "时候", "时", "吗", "呢", "啊",
    "效果", "发动", "使用", "用", "存在", "进行", "需要",
}

_openai_client: OpenAI | None = None


def _openai() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def _open() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


# -------- shared data types --------

@dataclass
class Hit:
    id: int
    name: str
    tags: str
    desc: str
    score: float
    source: str = "card"  # "card" | "rule"

    def to_context_block(self) -> str:
        if self.source == "card":
            return f"[卡号 {self.id}] {self.name}（{self.tags}）\n{self.desc}"
        if self.source == "ocg-rule":
            return f"[规则书 §{self.tags} p.{self.id}]\n{self.desc}"
        # kt-notes / memory
        label = {"kt-notes": "KT笔记", "memory": "笔记"}.get(self.source, self.source)
        return f"[{label}: {self.tags}]\n{self.desc}"


# -------- query tokenizer --------

def _build_fts_query(query: str) -> str:
    raw = [
        _FTS_SPECIAL.sub("", t).strip()
        for t in jieba.cut(query, cut_all=False)
    ]
    tokens = [
        t for t in raw
        if t and len(t) >= 2 and t not in _STOPWORDS and any(c.isalnum() for c in t)
    ]
    seen: set[str] = set()
    tokens = [t for t in tokens if not (t in seen or seen.add(t))]
    if not tokens:
        tokens = [t for t in raw if t and any(c.isalnum() for c in t)]
        if not tokens:
            return ""
    return " OR ".join(f'"{t}"' for t in tokens)


# -------- card search (FTS only) --------

def search_cards(query: str, limit: int = 8) -> list[Hit]:
    fts_q = _build_fts_query(query)
    if not fts_q:
        return []
    with _open() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.name, c.tags, c.desc,
                   bm25(cards_fts, 5.0, 2.0, 1.0) AS score
            FROM cards_fts
            JOIN cards c ON c.id = cards_fts.rowid
            WHERE cards_fts MATCH ?
            ORDER BY score ASC
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
    return [
        Hit(r["id"], r["name"], r["tags"], r["desc"], r["score"], source="card")
        for r in rows
    ]


def search_cards_vector(query: str, limit: int = 8) -> list[Hit]:
    vec = _embed_query(query)
    with _open() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.name, c.tags, c.desc, v.distance
            FROM cards_vec v
            JOIN cards c ON c.id = v.rowid
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance ASC
            """,
            (sqlite_vec.serialize_float32(vec), limit),
        ).fetchall()
    return [
        Hit(r["id"], r["name"], r["tags"], r["desc"], r["distance"], source="card")
        for r in rows
    ]


def search_cards_hybrid(query: str, limit: int = 8, k_rrf: int = 10) -> list[Hit]:
    kw = search_cards(query, limit=limit * 2)
    vec = search_cards_vector(query, limit=limit * 2)
    fused: dict[int, list] = {}
    for rank, h in enumerate(kw):
        fused.setdefault(h.id, [0.0, h])
        fused[h.id][0] += 1.0 / (k_rrf + rank)
    for rank, h in enumerate(vec):
        fused.setdefault(h.id, [0.0, h])
        fused[h.id][0] += 1.0 / (k_rrf + rank)
    merged = sorted(fused.values(), key=lambda x: x[0], reverse=True)[:limit]
    out = []
    for score, h in merged:
        h.score = score
        out.append(h)
    return out


def get_card(card_id: int) -> Hit | None:
    with _open() as conn:
        row = conn.execute(
            "SELECT id, name, tags, desc FROM cards WHERE id = ?",
            (card_id,),
        ).fetchone()
    if not row:
        return None
    return Hit(row["id"], row["name"], row["tags"], row["desc"], 0.0, source="card")


# -------- rulebook search --------

def _chunk_row_to_hit(row: sqlite3.Row, score: float) -> Hit:
    src = row["source"] if "source" in row.keys() else "ocg-rule"
    label = {"ocg-rule": "规则书", "kt-notes": "KT笔记", "memory": "笔记"}.get(src, src)
    return Hit(
        id=row["page"] or 0,
        name=f"{label} {row['section']}",
        tags=row["section"] or "",
        desc=row["content"],
        score=score,
        source=src,
    )


def search_rules_keyword(query: str, limit: int = 8) -> list[Hit]:
    fts_q = _build_fts_query(query)
    if not fts_q:
        return []
    with _open() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.source, c.section, c.page, c.content,
                   bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY score ASC
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
    return [_chunk_row_to_hit(r, r["score"]) for r in rows]


def _embed_query(query: str) -> list[float]:
    resp = _openai().embeddings.create(
        model=EMBED_MODEL, input=query, encoding_format="float"
    )
    return resp.data[0].embedding


def search_rules_vector(query: str, limit: int = 8) -> list[Hit]:
    vec = _embed_query(query)
    with _open() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.source, c.section, c.page, c.content, v.distance
            FROM chunks_vec v
            JOIN chunks c ON c.id = v.rowid
            WHERE v.embedding MATCH ?
              AND k = ?
            ORDER BY v.distance ASC
            """,
            (sqlite_vec.serialize_float32(vec), limit),
        ).fetchall()
    return [_chunk_row_to_hit(r, r["distance"]) for r in rows]


def search_rules_hybrid(query: str, limit: int = 8, k_rrf: int = 10) -> list[Hit]:
    """
    Reciprocal Rank Fusion: score = sum(1 / (k + rank)) across keyword & vector lists.
    """
    kw_hits = search_rules_keyword(query, limit=limit * 2)
    vec_hits = search_rules_vector(query, limit=limit * 2)

    def key(h: Hit) -> str:
        return f"{h.tags}|{h.desc[:80]}"

    fused: dict[str, list] = {}
    for rank, h in enumerate(kw_hits):
        k = key(h)
        fused.setdefault(k, [0.0, h])
        fused[k][0] += 1.0 / (k_rrf + rank)
    for rank, h in enumerate(vec_hits):
        k = key(h)
        fused.setdefault(k, [0.0, h])
        fused[k][0] += 1.0 / (k_rrf + rank)

    merged = sorted(fused.values(), key=lambda x: x[0], reverse=True)[:limit]
    out = []
    for score, h in merged:
        h.score = score
        out.append(h)
    return out


# -------- entrypoint for /chat --------

def retrieve_for_chat(query: str, card_k: int = 5, rule_k: int = 6) -> list[Hit]:
    """同时召回卡片和规则书，组合返回。卡在前规则在后便于 prompt 组织。"""
    cards = search_cards_hybrid(query, limit=card_k)
    rules = search_rules_hybrid(query, limit=rule_k)
    return cards + rules
