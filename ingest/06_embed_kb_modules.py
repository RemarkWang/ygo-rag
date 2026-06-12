"""
alphakt_kb 剩余 9 个结构化 JSON → ygo.db chunks/chunks_fts/chunks_vec.

每个文件 → 多个 chunks（按二级 key 切，每个 chunk 自包含 JSON 片段）。
source 标签按文件命名：kt-{module}。
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import jieba
import sqlite_vec
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")
JIEBA_DICT = ROOT / "store" / "jieba_userdict.txt"
KB = Path("/Users/remark/Documents/游戏王/KT/数据/知识库/alphakt_kb")
EMBED_MODEL = "text-embedding-3-large"
BATCH_SIZE = 64

# 每个文件 → (source_tag, header_prefix, chunk_strategy)
MODULES = [
    ("cards.json",            "kt-card-meta",   "cards"),
    ("synchro_recipes.json",  "kt-recipes",     "flat"),
    ("handtrap_model.json",   "kt-handtraps",   "nested"),
    ("search_priors.json",    "kt-search",      "nested"),
    ("chain_patterns.json",   "kt-chains",      "patterns"),
    ("semantic_action_map.json", "kt-action-map", "selectors"),
    ("action_space.json",     "kt-action-space","flat"),
    ("stages.json",           "kt-stages",      "stages"),
    ("reward_spec.json",      "kt-rewards",     "flat"),
]


@dataclass
class Chunk:
    source: str
    section: str
    page: int
    content: str


def chunks_from_cards(data: dict, source: str) -> list[Chunk]:
    out = []
    for i, c in enumerate(data.get("cards", [])):
        name = c.get("name") or c.get("short_name") or f"card-{i}"
        body = f"# {name} (KT 语义元数据)\n\n{json.dumps(c, ensure_ascii=False, indent=2)}"
        out.append(Chunk(source, f"alphakt_kb cards » {name}", i + 1, body))
    return out


def chunks_flat(data: dict, source: str, file_label: str) -> list[Chunk]:
    """顶层每个 (key, value) 切一个 chunk。"""
    out = []
    for i, (k, v) in enumerate(data.items()):
        body = (
            f"# {file_label} » {k}\n\n"
            f"{json.dumps({k: v}, ensure_ascii=False, indent=2)}"
        )
        out.append(Chunk(source, f"alphakt_kb {file_label} » {k}", i + 1, body))
    return out


def chunks_nested(data: dict, source: str, file_label: str) -> list[Chunk]:
    """二级展开：顶层 dict 里嵌套 dict 的子项各自一个 chunk；其它项合一个 chunk。"""
    out = []
    summary = {}
    idx = 0
    for k, v in data.items():
        if isinstance(v, dict) and len(v) > 1:
            for sk, sv in v.items():
                idx += 1
                body = (
                    f"# {file_label} » {k} » {sk}\n\n"
                    f"{json.dumps({sk: sv}, ensure_ascii=False, indent=2)}"
                )
                out.append(Chunk(source, f"alphakt_kb {file_label} » {k} » {sk}", idx, body))
        else:
            summary[k] = v
    if summary:
        idx += 1
        body = f"# {file_label} » 概览\n\n{json.dumps(summary, ensure_ascii=False, indent=2)}"
        out.append(Chunk(source, f"alphakt_kb {file_label} » 概览", idx, body))
    return out


def chunks_patterns(data: dict, source: str, file_label: str) -> list[Chunk]:
    """patterns 列表里每条单独 chunk。"""
    out = []
    head = {k: v for k, v in data.items() if k != "patterns"}
    head_body = f"# {file_label} » 总览\n\n{json.dumps(head, ensure_ascii=False, indent=2)}"
    out.append(Chunk(source, f"alphakt_kb {file_label} » 总览", 1, head_body))
    for i, p in enumerate(data.get("patterns", [])):
        name = p.get("name") or p.get("id") or f"pattern-{i+1}"
        body = (
            f"# {file_label} » 模式 {name}\n\n"
            f"{json.dumps(p, ensure_ascii=False, indent=2)}"
        )
        out.append(Chunk(source, f"alphakt_kb {file_label} » {name}", i + 2, body))
    return out


def chunks_selectors(data: dict, source: str, file_label: str) -> list[Chunk]:
    out = []
    head = {k: v for k, v in data.items() if k != "selectors"}
    head_body = f"# {file_label} » 总览\n\n{json.dumps(head, ensure_ascii=False, indent=2)}"
    out.append(Chunk(source, f"alphakt_kb {file_label} » 总览", 1, head_body))
    for i, (sel, info) in enumerate(data.get("selectors", {}).items()):
        body = f"# {file_label} » selector {sel}\n\n{json.dumps({sel: info}, ensure_ascii=False, indent=2)}"
        out.append(Chunk(source, f"alphakt_kb {file_label} » {sel}", i + 2, body))
    return out


def chunks_stages(data: dict, source: str, file_label: str) -> list[Chunk]:
    out = []
    for i, stage in enumerate(data.get("stages", [])):
        name = stage.get("name") or stage.get("id") or f"stage-{i}"
        body = f"# {file_label} » {name}\n\n{json.dumps(stage, ensure_ascii=False, indent=2)}"
        out.append(Chunk(source, f"alphakt_kb {file_label} » {name}", i + 1, body))
    rest = {k: v for k, v in data.items() if k != "stages"}
    if rest:
        body = f"# {file_label} » 其它规则\n\n{json.dumps(rest, ensure_ascii=False, indent=2)}"
        out.append(Chunk(source, f"alphakt_kb {file_label} » 其它规则", len(out) + 1, body))
    return out


STRATEGY_MAP = {
    "cards": chunks_from_cards,
    "flat": chunks_flat,
    "nested": chunks_nested,
    "patterns": chunks_patterns,
    "selectors": chunks_selectors,
    "stages": chunks_stages,
}


def open_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    return con


def tokenize_zh(text: str) -> str:
    return " ".join(jieba.cut(text, cut_all=False)) if text else ""


def main() -> None:
    if JIEBA_DICT.exists():
        jieba.load_userdict(str(JIEBA_DICT))

    all_chunks: list[Chunk] = []
    print("[1/3] Building chunks")
    for fname, source, strategy in MODULES:
        path = KB / fname
        if not path.exists():
            print(f"  warn: {path} missing, skipping")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        file_label = fname.replace(".json", "")
        builder = STRATEGY_MAP[strategy]
        if strategy in ("cards",):
            chs = builder(data, source)
        else:
            chs = builder(data, source, file_label)
        print(f"  {fname:<28s} {strategy:<10s} -> {len(chs)} chunks")
        all_chunks.extend(chs)

    sizes = [len(c.content) for c in all_chunks]
    print(f"  total {len(all_chunks)} chunks  median={sorted(sizes)[len(sizes)//2]} chars  total={sum(sizes)}")

    print("[2/3] Replacing previously inserted kt-* module chunks")
    sources = tuple(m[1] for m in MODULES)
    con = open_db()
    ph = ",".join("?" * len(sources))
    old = [r[0] for r in con.execute(
        f"SELECT id FROM chunks WHERE source IN ({ph})", sources
    ).fetchall()]
    if old:
        ph2 = ",".join("?" * len(old))
        con.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({ph2})", old)
        con.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({ph2})", old)
        con.execute(f"DELETE FROM chunks WHERE id IN ({ph2})", old)
        con.commit()
        print(f"  removed {len(old)} previous module chunks")

    print("[3/3] Embedding + insert")
    client = OpenAI()
    inserted = 0
    t0 = time.time()
    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[i:i + BATCH_SIZE]
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=[c.content for c in batch],
            encoding_format="float",
        )
        for c, d in zip(batch, resp.data):
            cur = con.execute(
                "INSERT INTO chunks (source, section, page, content, char_len) "
                "VALUES (?,?,?,?,?)",
                (c.source, c.section, c.page, c.content, len(c.content)),
            )
            rid = cur.lastrowid
            con.execute(
                "INSERT INTO chunks_fts (rowid, content) VALUES (?,?)",
                (rid, tokenize_zh(c.content)),
            )
            con.execute(
                "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                (rid, sqlite_vec.serialize_float32(d.embedding)),
            )
            inserted += 1
        con.commit()
        print(f"  batch {i//BATCH_SIZE + 1}: {inserted}/{len(all_chunks)}  {time.time()-t0:.1f}s")

    con.execute("ANALYZE")
    con.close()
    print(f"Done. {inserted} module chunks embedded.")


if __name__ == "__main__":
    main()
