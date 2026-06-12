"""
cards.cdb → store/ygo.db
- 解码 type/race/attribute/level/atk/def bitfield 为中文
- alias != 0 的替身卡跳过（保留典型 id）
- 建 FTS5 虚表 cards_fts(name, desc, tags) 用 unicode61 分词 + jieba 预切
"""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import jieba
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CARDS_CDB = os.environ.get(
    "YGO_CARDS_CDB",
    "/Users/remark/Library/Application Support/MyCardLibrary/ygopro/cards.cdb",
)
OUT_DB = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")

# YGOPro bitfield constants (subset, covers common cases)
TYPE_FLAGS = [
    (0x1, "怪兽"), (0x2, "魔法"), (0x4, "陷阱"),
    (0x10, "通常"), (0x20, "效果"), (0x40, "融合"), (0x80, "仪式"),
    (0x200, "灵魂"), (0x400, "同盟"), (0x800, "二重"),
    (0x1000, "调整"), (0x2000, "同调"), (0x4000, "衍生物"),
    (0x10000, "速攻"), (0x20000, "永续"), (0x40000, "装备"),
    (0x80000, "场地"), (0x100000, "反击"),
    (0x800000, "超量"), (0x2000000, "灵摆"), (0x4000000, "特殊召唤"),
    (0x8000000, "连接"),
]
RACE_MAP = {
    0x1: "战士", 0x2: "魔法师", 0x4: "天使", 0x8: "恶魔", 0x10: "不死",
    0x20: "机械", 0x40: "水", 0x80: "炎", 0x100: "岩石", 0x200: "鸟兽",
    0x400: "植物", 0x800: "昆虫", 0x1000: "雷", 0x2000: "龙", 0x4000: "兽",
    0x8000: "兽战士", 0x10000: "恐龙", 0x20000: "鱼", 0x40000: "海龙",
    0x80000: "爬虫", 0x100000: "念动力", 0x200000: "幻神兽", 0x400000: "创造神",
    0x800000: "幻龙", 0x1000000: "电子人", 0x2000000: "魔幻界",
}
ATTR_MAP = {
    0x1: "地", 0x2: "水", 0x4: "炎", 0x8: "风",
    0x10: "光", 0x20: "暗", 0x40: "神",
}


def decode_bits(value: int, table: list[tuple[int, str]]) -> list[str]:
    return [name for bit, name in table if value & bit]


def decode_first(value: int, table: dict[int, str]) -> str | None:
    return table.get(value)


def decode_level_link(value: int, is_link: bool) -> str:
    # For non-link: lower 8 bits = level, bits 16-23 = scale (pendulum)
    if is_link:
        return f"LINK-{value & 0xff}"
    lvl = value & 0xff
    scale_hi = (value >> 24) & 0xff
    scale_lo = (value >> 16) & 0xff
    if scale_hi or scale_lo:
        return f"{lvl}星(灵摆 {scale_lo}/{scale_hi})"
    return f"{lvl}星" if lvl else ""


def card_to_text(row: sqlite3.Row) -> tuple[str, str]:
    """Return (tags_string, full_markdown). tags_string used by FTS for filters."""
    types = decode_bits(row["type"], TYPE_FLAGS)
    is_link = "连接" in types
    is_monster = "怪兽" in types

    parts: list[str] = []
    if is_monster:
        race = decode_first(row["race"], RACE_MAP) or ""
        attr = decode_first(row["attribute"], ATTR_MAP) or ""
        lvl = decode_level_link(row["level"], is_link)
        if attr:
            parts.append(f"{attr}属性")
        if race:
            parts.append(f"{race}族")
        if lvl:
            parts.append(lvl)
        atk = row["atk"]
        df = row["def"]
        if atk is not None:
            parts.append(f"攻击力{atk if atk >= 0 else '?'}")
        if not is_link and df is not None:
            parts.append(f"守备力{df if df >= 0 else '?'}")
    parts.extend(types)

    tags = " ".join(parts)
    md = (
        f"# {row['name']}\n\n"
        f"卡号: {row['id']}\n"
        f"分类: {tags}\n\n"
        f"## 效果\n\n{(row['desc'] or '').strip()}\n"
    )
    return tags, md


def tokenize_zh(text: str) -> str:
    """jieba 分词后空格分隔，让 FTS5 unicode61 能按词命中中文。"""
    if not text:
        return ""
    return " ".join(jieba.cut(text, cut_all=False))


JIEBA_DICT_PATH = ROOT / "store" / "jieba_userdict.txt"


def write_jieba_dict(names: list[str]) -> None:
    """卡名作为高频用户词，避免「灰流丽」被切成「灰|流丽」。"""
    JIEBA_DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = {f"{n} 10000 n" for n in names if n and len(n) >= 2}
    JIEBA_DICT_PATH.write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")


def main() -> None:
    if not Path(CARDS_CDB).exists():
        sys.exit(f"cards.cdb not found at {CARDS_CDB}")

    OUT_DB.parent.mkdir(parents=True, exist_ok=True)
    corpus_cards = ROOT / "corpus" / "cards"
    corpus_cards.mkdir(parents=True, exist_ok=True)

    src = sqlite3.connect(CARDS_CDB)
    src.row_factory = sqlite3.Row

    # Pre-pass: dump all names into a jieba user dict, then load it before tokenizing.
    pre_names = [
        r["name"] for r in src.execute(
            "SELECT t.name FROM texts t JOIN datas d ON t.id=d.id "
            "WHERE d.alias=0 OR d.alias=t.id"
        )
    ]
    write_jieba_dict(pre_names)
    jieba.load_userdict(str(JIEBA_DICT_PATH))

    dst = sqlite3.connect(OUT_DB)
    dst.executescript("""
        DROP TABLE IF EXISTS cards;
        DROP TABLE IF EXISTS cards_fts;
        CREATE TABLE cards (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            tags TEXT NOT NULL,
            desc TEXT NOT NULL,
            type INTEGER, race INTEGER, attribute INTEGER,
            level INTEGER, atk INTEGER, def_ INTEGER,
            ot INTEGER, setcode INTEGER, category INTEGER
        );
        CREATE VIRTUAL TABLE cards_fts USING fts5(
            name, tags, desc,
            content='cards', content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
    """)

    rows = src.execute("""
        SELECT t.id, t.name, t.desc,
               d.type, d.race, d.attribute, d.level, d.atk, d.def,
               d.alias, d.ot, d.setcode, d.category
        FROM texts t JOIN datas d ON t.id = d.id
        WHERE d.alias = 0 OR d.alias = t.id
        ORDER BY t.id
    """).fetchall()

    insert_sql = """
        INSERT INTO cards (id, name, tags, desc, type, race, attribute,
                           level, atk, def_, ot, setcode, category)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """
    fts_sql = "INSERT INTO cards_fts (rowid, name, tags, desc) VALUES (?,?,?,?)"

    inserted = 0
    for row in rows:
        if not row["name"]:
            continue
        tags, md = card_to_text(row)
        name_tok = tokenize_zh(row["name"])
        desc_tok = tokenize_zh(row["desc"] or "")
        tags_tok = tokenize_zh(tags)

        dst.execute(insert_sql, (
            row["id"], row["name"], tags, row["desc"] or "",
            row["type"], row["race"], row["attribute"],
            row["level"], row["atk"], row["def"],
            row["ot"], row["setcode"], row["category"],
        ))
        dst.execute(fts_sql, (row["id"], name_tok, tags_tok, desc_tok))

        # Per-card markdown (optional, useful for grep / future re-chunking)
        (corpus_cards / f"{row['id']}.md").write_text(md, encoding="utf-8")
        inserted += 1

    dst.commit()
    dst.execute("ANALYZE")
    dst.close()
    src.close()
    print(f"Exported {inserted} cards to {OUT_DB}")
    print(f"Per-card markdown in {corpus_cards}")


if __name__ == "__main__":
    main()
