"""
ocg-rule PDF → chunks → OpenAI embedding → ygo.db (sqlite-vec)

设计：
- 提取所有页文本，按页号保留来源
- 章节启发式切块：识别 "N.N(.N)? 标题" 形式的小节起点
- 兜底滑窗：每个 chunk 控制在 ~700 字以内，重叠 ~150 字
- 写入两张表：
    - chunks(id, source, section, page, content, char_len)
    - chunks_vec (rowid, embedding)  — sqlite-vec 虚表
- chunks_fts 复用 FTS5，让规则书也能走关键词检索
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
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PDF_PATH = Path(os.environ.get(
    "YGO_RULEBOOK_PDF",
    "/Users/remark/Documents/游戏王/ocg-rule-readthedocs-io-zh-cn-latest.pdf",
))
DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")
JIEBA_DICT = ROOT / "store" / "jieba_userdict.txt"

EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072
CHUNK_MAX_CHARS = 700
CHUNK_OVERLAP = 150
BATCH_SIZE = 64  # OpenAI batch size for embeddings


SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,3})\s+(\S[^\n]{0,60})$", re.MULTILINE)


@dataclass
class Chunk:
    source: str
    section: str
    page: int
    content: str


def extract_pages(pdf: Path) -> list[str]:
    r = PdfReader(str(pdf))
    pages = []
    for p in r.pages:
        txt = p.extract_text() or ""
        # 抹掉所有页都带的 header noise
        txt = txt.replace("ocg-rule Documentation", "")
        pages.append(txt.strip())
    return pages


def split_by_sections(pages: list[str], skip_first: int = 12) -> list[Chunk]:
    """
    扫描每一页文本，识别 'X.Y(.Z)? 标题' 起点切段。skip_first 跳过封面+目录。
    每个识别到的小节聚合多页直到下一个小节起点。
    """
    chunks: list[Chunk] = []
    current_section = "前言"
    current_page = skip_first + 1
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if not text:
            return
        # 长文本再做滑窗
        for sub in window_split(text, CHUNK_MAX_CHARS, CHUNK_OVERLAP):
            chunks.append(Chunk(
                source="ocg-rule",
                section=current_section,
                page=current_page,
                content=sub,
            ))

    for page_idx in range(skip_first, len(pages)):
        page_text = pages[page_idx]
        if not page_text:
            continue
        # 在本页内按章节起点切
        lines = page_text.split("\n")
        line_buf: list[str] = []

        for line in lines:
            m = SECTION_RE.match(line)
            if m and len(m.group(1).split(".")) >= 2:
                # 命中小节标题：先 flush 旧的
                if line_buf:
                    buf.extend(line_buf)
                    line_buf = []
                flush()
                buf = []
                current_section = f"{m.group(1)} {m.group(2).strip()}"
                current_page = page_idx + 1
            else:
                line_buf.append(line)

        if line_buf:
            buf.extend(line_buf)

    flush()
    return chunks


def window_split(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        # 尽量在句号/换行处断
        if end < n:
            cut = max(
                text.rfind("。", start, end),
                text.rfind("\n", start, end),
                text.rfind("；", start, end),
            )
            if cut > start + max_chars // 2:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [s for s in out if s]


def tokenize_zh(text: str) -> str:
    if not text:
        return ""
    return " ".join(jieba.cut(text, cut_all=False))


def embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        encoding_format="float",
    )
    return [d.embedding for d in resp.data]


def open_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    return con


def init_schema(con: sqlite3.Connection) -> None:
    con.executescript(f"""
        DROP TABLE IF EXISTS chunks;
        DROP TABLE IF EXISTS chunks_fts;
        DROP TABLE IF EXISTS chunks_vec;
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            section TEXT,
            page INTEGER,
            content TEXT NOT NULL,
            char_len INTEGER
        );
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            content,
            content='chunks', content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE VIRTUAL TABLE chunks_vec USING vec0(
            embedding float[{EMBED_DIM}]
        );
    """)


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    if not PDF_PATH.exists():
        sys.exit(f"PDF not found: {PDF_PATH}")
    if JIEBA_DICT.exists():
        jieba.load_userdict(str(JIEBA_DICT))

    print(f"[1/4] Extracting pages from {PDF_PATH.name}")
    pages = extract_pages(PDF_PATH)
    print(f"      {len(pages)} pages")

    print("[2/4] Section-aware chunking")
    chunks = split_by_sections(pages)
    sizes = [len(c.content) for c in chunks]
    print(f"      {len(chunks)} chunks  min={min(sizes)} median={sorted(sizes)[len(sizes)//2]} max={max(sizes)} total_chars={sum(sizes)}")

    if dry_run:
        print()
        for c in chunks[:2] + chunks[len(chunks)//2:len(chunks)//2+2] + chunks[-2:]:
            print(f"  --- section={c.section} page={c.page} len={len(c.content)} ---")
            print("  " + c.content[:200].replace("\n", " ⏎ "))
            print()
        # Estimate cost: text-embedding-3-large is $0.13/1M tokens, Chinese ~0.6 tok/char
        est_tokens = sum(sizes) * 0.6
        print(f"  estimated tokens: {est_tokens:.0f}  est cost: ${est_tokens/1_000_000*0.13:.4f}")
        return

    print("[3/4] Init DB schema")
    con = open_db()
    init_schema(con)

    print("[4/4] Embedding + insert")
    client = OpenAI()
    inserted = 0
    t0 = time.time()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        vectors = embed_batch(client, [c.content for c in batch])
        for c, vec in zip(batch, vectors):
            cur = con.execute(
                "INSERT INTO chunks (source, section, page, content, char_len) "
                "VALUES (?,?,?,?,?)",
                (c.source, c.section, c.page, c.content, len(c.content)),
            )
            rowid = cur.lastrowid
            con.execute(
                "INSERT INTO chunks_fts (rowid, content) VALUES (?,?)",
                (rowid, tokenize_zh(c.content)),
            )
            con.execute(
                "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                (rowid, sqlite_vec.serialize_float32(vec)),
            )
            inserted += 1
        con.commit()
        elapsed = time.time() - t0
        print(f"  batch {i//BATCH_SIZE + 1}: {inserted}/{len(chunks)}  ({elapsed:.1f}s)")

    con.execute("ANALYZE")
    con.close()
    print(f"Done. {inserted} chunks embedded into {DB_PATH}")


if __name__ == "__main__":
    main()
