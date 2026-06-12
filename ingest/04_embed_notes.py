"""
Embed KT 文档 + memory 笔记 → ygo.db chunks/chunks_fts/chunks_vec.

Markdown-aware chunking: split on H1/H2 headers, then sliding window if oversize.
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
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

EMBED_MODEL = "text-embedding-3-large"
CHUNK_MAX = 1200
CHUNK_OVERLAP = 200
BATCH_SIZE = 32

SOURCES: list[tuple[str, Path]] = [
    ("kt-notes", Path("/Users/remark/Documents/游戏王/KT/文档/卡组与规则")),
    ("memory", Path("/Users/remark/.claude/projects/-Users-remark/memory")),
]
MEMORY_INCLUDE = re.compile(r"^(project_(kt|yrp|yrp3d|ygo)_|feedback_kt_)")

H_LINE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass
class Chunk:
    source: str
    section: str
    page: int  # not really a page; we'll store file line number
    content: str


def md_split(text: str, file_label: str) -> list[tuple[str, int, str]]:
    """Return list of (section, line_no, body) split on H1/H2."""
    out: list[tuple[str, int, str]] = []
    cur_section = file_label
    cur_line = 1
    buf: list[str] = []
    for i, line in enumerate(text.splitlines(), start=1):
        m = H_LINE.match(line)
        if m and len(m.group(1)) <= 2:
            if buf:
                out.append((cur_section, cur_line, "\n".join(buf).strip()))
                buf = []
            cur_section = f"{file_label} » {m.group(2).strip()}"
            cur_line = i
        else:
            buf.append(line)
    if buf:
        out.append((cur_section, cur_line, "\n".join(buf).strip()))
    return [(s, ln, body) for s, ln, body in out if body]


def window(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            cut = max(text.rfind("。", start, end), text.rfind("\n", start, end))
            if cut > start + max_chars // 2:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [s for s in out if s]


def discover(source: str, root: Path) -> list[Path]:
    if not root.exists():
        print(f"  warn: {root} missing, skipping {source}")
        return []
    files = []
    for p in sorted(root.glob("*.md")):
        if source == "memory" and not MEMORY_INCLUDE.match(p.name):
            continue
        files.append(p)
    return files


def collect_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, root in SOURCES:
        files = discover(source, root)
        print(f"  {source}: {len(files)} files in {root}")
        for fp in files:
            text = fp.read_text(encoding="utf-8")
            label = fp.stem
            for section, line_no, body in md_split(text, label):
                for sub in window(body, CHUNK_MAX, CHUNK_OVERLAP):
                    chunks.append(Chunk(source=source, section=section,
                                        page=line_no, content=sub))
    return chunks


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

    print("[1/3] Collecting notes")
    chunks = collect_chunks()
    sizes = [len(c.content) for c in chunks]
    if not chunks:
        sys.exit("no chunks collected")
    print(f"  total {len(chunks)} chunks  median={sorted(sizes)[len(sizes)//2]} chars")

    print("[2/3] Removing previously inserted notes (sources: kt-notes, memory)")
    con = open_db()
    # Cascade: delete from chunks_vec/chunks_fts by id of matching chunks
    old_ids = [r[0] for r in con.execute(
        "SELECT id FROM chunks WHERE source IN ('kt-notes','memory')"
    ).fetchall()]
    if old_ids:
        placeholders = ",".join("?" * len(old_ids))
        con.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({placeholders})", old_ids)
        con.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({placeholders})", old_ids)
        con.execute(f"DELETE FROM chunks WHERE id IN ({placeholders})", old_ids)
        con.commit()
        print(f"  removed {len(old_ids)} old rows")

    print("[3/3] Embedding + insert")
    client = OpenAI()
    inserted = 0
    t0 = time.time()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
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
        print(f"  batch {i//BATCH_SIZE + 1}: {inserted}/{len(chunks)}  ({time.time()-t0:.1f}s)")

    con.execute("ANALYZE")
    con.close()
    print(f"Done. {inserted} note chunks embedded.")


if __name__ == "__main__":
    main()
