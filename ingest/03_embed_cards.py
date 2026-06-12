"""
Embed every card in ygo.db.cards into cards_vec (sqlite-vec).

每张卡的 embed 文本 = "{name}\n{tags}\n{desc}"。
~14k 卡，batch 64，约 5 分钟，成本 ~$0.3。
"""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import sqlite_vec
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072
BATCH_SIZE = 96


def open_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    con.row_factory = sqlite3.Row
    return con


def main() -> None:
    con = open_db()

    # Idempotent: drop and recreate cards_vec
    con.execute("DROP TABLE IF EXISTS cards_vec")
    con.execute(
        f"CREATE VIRTUAL TABLE cards_vec USING vec0(embedding float[{EMBED_DIM}])"
    )

    cards = con.execute("SELECT id, name, tags, desc FROM cards ORDER BY id").fetchall()
    print(f"{len(cards)} cards to embed")

    client = OpenAI()
    inserted = 0
    t0 = time.time()
    for i in range(0, len(cards), BATCH_SIZE):
        batch = cards[i:i + BATCH_SIZE]
        texts = [f"{c['name']}\n{c['tags']}\n{c['desc']}" for c in batch]
        resp = client.embeddings.create(
            model=EMBED_MODEL, input=texts, encoding_format="float"
        )
        for c, d in zip(batch, resp.data):
            con.execute(
                "INSERT INTO cards_vec (rowid, embedding) VALUES (?, ?)",
                (c["id"], sqlite_vec.serialize_float32(d.embedding)),
            )
            inserted += 1
        con.commit()
        elapsed = time.time() - t0
        rate = inserted / max(elapsed, 0.1)
        eta = (len(cards) - inserted) / max(rate, 0.1)
        print(
            f"  batch {i//BATCH_SIZE + 1}: {inserted}/{len(cards)}  "
            f"{elapsed:.1f}s  rate={rate:.0f}/s  eta={eta:.0f}s"
        )

    con.execute("ANALYZE")
    con.close()
    print(f"Done. {inserted} card vectors written to {DB_PATH}")


if __name__ == "__main__":
    main()
