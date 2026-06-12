"""
KT alphakt_kb 知识库 → ygo.db chunks/chunks_fts/chunks_vec.

入库来源：
- trajectory_corpus.jsonl   588 局先攻 KT
- back_attack_corpus.jsonl  556 局后攻 KT
- examples.json             6 条精炼典型对局
- combo_priors.json         593 局统计

切块策略：
- trajectory/back_attack 按 stage_no 切，每局每 stage 一个 chunk
- 大 stage（步骤多 > ~25）再用滑窗
- chunk 头部都加 opening hand / outcome / 双方 deck 作为上下文
- 同 game 同 stage 内同一步重复（源数据重复）→ 去重相邻同 type+card+stage

source 标签：
- kt-forward-traj
- kt-back-traj
- kt-examples
- kt-priors
"""
from __future__ import annotations

import json
import os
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
KB = Path("/Users/remark/Documents/游戏王/KT/数据/知识库/alphakt_kb")

EMBED_MODEL = "text-embedding-3-large"
CHUNK_MAX = 1400
CHUNK_OVERLAP = 200
BATCH_SIZE = 64


@dataclass
class Chunk:
    source: str
    section: str
    page: int        # 在 ingester 里用作"行号/游戏序号"，仅展示用
    content: str


def dedup_consecutive(steps: list[dict]) -> list[dict]:
    out = []
    last_key = None
    for s in steps:
        a = s.get("action", {})
        k = (s.get("stage_no"), a.get("type"), a.get("card"))
        if k == last_key:
            continue
        last_key = k
        out.append(s)
    return out


def fmt_step(s: dict) -> str:
    a = s.get("action", {})
    stage = s.get("route_stage") or s.get("phase") or ""
    return (
        f"- [{s.get('stage_no','?')}.{stage}] "
        f"{a.get('type','?')} {a.get('card','')} "
        f"⇒ {a.get('tactical_goal','')} "
        f"({a.get('reason','')})"
    )


def forward_trajectory_chunks(g: dict) -> list[Chunk]:
    """先攻 corpus: 按 stage_no 切。"""
    header = [
        f"# KT 先攻 对局 {g['game_id']}",
        f"来源: {g.get('source','?')}    胜负: {g.get('outcome','?')}",
        f"P0(KT)={g.get('p0_name','?')}  vs  P1={g.get('p1_name','?')}",
        f"开手: {' / '.join(g.get('opening_hand', []))}",
    ]
    steps = dedup_consecutive(g.get("trajectory", []))
    by_stage: dict[int, list[dict]] = {}
    for s in steps:
        by_stage.setdefault(s.get("stage_no", 0), []).append(s)

    chunks = []
    for stage_no in sorted(by_stage.keys()):
        stage_steps = by_stage[stage_no]
        stage_label = f"Stage {stage_no}"
        body = "\n".join(header + [
            "",
            f"## {stage_label}（共 {len(stage_steps)} 步）",
            ""
        ] + [fmt_step(s) for s in stage_steps])
        # 大 stage 二次切
        for piece in window(body, CHUNK_MAX, CHUNK_OVERLAP):
            chunks.append(Chunk(
                source="kt-forward-traj",
                section=f"先攻 {g['game_id']} » Stage{stage_no}",
                page=stage_no,
                content=piece,
            ))
    return chunks


def back_trajectory_chunks(g: dict) -> list[Chunk]:
    """后攻 corpus: 按 turn 切，每回合只展示有语义标注的步骤；其它 opponent 动作折叠为一行摘要。"""
    header = [
        f"# KT 后攻 对局 {g['game_id']}",
        f"来源: {g.get('source','?')}    胜负: {g.get('outcome','?')}",
        f"KT_P{g.get('kt_player')}={g.get('kt_name','?')}  vs  对手={g.get('opponent_name','?')}（{g.get('opponent_deck','?')}）",
        f"先攻: {g.get('first_player','?')}    回合数: {g.get('turns_played','?')}",
        f"开手: {' / '.join(g.get('opening_hand', []))}",
    ]
    steps = dedup_consecutive(g.get("trajectory", []))
    by_turn: dict[int, list[dict]] = {}
    for s in steps:
        by_turn.setdefault(s.get("turn", 0), []).append(s)

    chunks = []
    for turn in sorted(by_turn.keys()):
        turn_steps = by_turn[turn]
        kt_steps = [s for s in turn_steps if s.get("actor") == "kt"]
        opp_steps = [s for s in turn_steps if s.get("actor") != "kt"]
        if not kt_steps and not opp_steps:
            continue

        body_lines = header + [
            "",
            f"## 第 {turn} 回合（KT 动作 {len(kt_steps)} 步，对手动作 {len(opp_steps)} 步）",
            ""
        ]
        for s in kt_steps:
            phase = s.get("phase", "")
            a = s.get("action", {})
            chain = f" ch{a.get('chain_no')}" if a.get("chain_no") else ""
            body_lines.append(
                f"- [T{turn} KT {phase}{chain}] {a.get('type','?')} {a.get('card','')}"
            )
        if opp_steps:
            cards = [a.get("action", {}).get("card", "") for a in opp_steps]
            cards = [c for c in cards if c and not c.startswith("#")]
            uniq = list(dict.fromkeys(cards))[:20]
            if uniq:
                body_lines.append(f"\n> 对手 T{turn} 动作涉及卡: {', '.join(uniq)}")

        body = "\n".join(body_lines)
        for piece in window(body, CHUNK_MAX, CHUNK_OVERLAP):
            chunks.append(Chunk(
                source="kt-back-traj",
                section=f"后攻 {g['game_id']} » T{turn}",
                page=turn,
                content=piece,
            ))
    return chunks


def window(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            cut = max(text.rfind("\n", start, end), text.rfind("。", start, end))
            if cut > start + max_chars // 2:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [s for s in out if s]


def examples_chunks() -> list[Chunk]:
    path = KB / "examples.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    # examples.json 是 list of dicts
    chunks = []
    items = data if isinstance(data, list) else data.get("examples", [])
    for i, ex in enumerate(items):
        title = ex.get("title") or ex.get("name") or f"example {i+1}"
        body = f"# KT 典型对局示例: {title}\n\n"
        body += json.dumps(ex, ensure_ascii=False, indent=2)
        for piece in window(body, CHUNK_MAX, CHUNK_OVERLAP):
            chunks.append(Chunk(
                source="kt-examples",
                section=f"示例 » {title}",
                page=i + 1,
                content=piece,
            ))
    return chunks


def combo_priors_chunks() -> list[Chunk]:
    path = KB / "combo_priors.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for key, val in data.items():
        body = f"# KT 模仿学习先验: {key}\n\n"
        body += json.dumps(val, ensure_ascii=False, indent=2)
        for piece in window(body, CHUNK_MAX, CHUNK_OVERLAP):
            chunks.append(Chunk(
                source="kt-priors",
                section=f"combo_priors » {key}",
                page=0,
                content=piece,
            ))
    return chunks


def open_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    return con


def tokenize_zh(text: str) -> str:
    return " ".join(jieba.cut(text, cut_all=False)) if text else ""


SOURCES_TO_REPLACE = (
    "kt-forward-traj", "kt-back-traj", "kt-examples", "kt-priors"
)


def main() -> None:
    if JIEBA_DICT.exists():
        jieba.load_userdict(str(JIEBA_DICT))

    print("[1/4] Loading KT knowledge base")
    fw = [json.loads(l) for l in (KB / "trajectory_corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    bk = [json.loads(l) for l in (KB / "back_attack_corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    print(f"  forward: {len(fw)} games   back: {len(bk)} games")

    print("[2/4] Chunking")
    all_chunks: list[Chunk] = []
    for g in fw:
        all_chunks.extend(forward_trajectory_chunks(g))
    for g in bk:
        all_chunks.extend(back_trajectory_chunks(g))
    all_chunks.extend(examples_chunks())
    all_chunks.extend(combo_priors_chunks())

    sizes = [len(c.content) for c in all_chunks]
    by_src: dict[str, int] = {}
    for c in all_chunks:
        by_src[c.source] = by_src.get(c.source, 0) + 1
    print(f"  total {len(all_chunks)} chunks  median={sorted(sizes)[len(sizes)//2]} chars")
    for s, n in by_src.items():
        print(f"    {s}: {n}")
    est_tokens = sum(sizes) * 0.6
    print(f"  est tokens: {est_tokens:,.0f}  est cost: ${est_tokens/1_000_000*0.13:.3f}")

    if "--dry-run" in sys.argv:
        print("\n--- sample chunks ---")
        for c in all_chunks[:1] + all_chunks[len(all_chunks)//2:len(all_chunks)//2+1] + all_chunks[-1:]:
            print(f"\n>>> {c.source} | {c.section} | len={len(c.content)}")
            print(c.content[:600])
        return

    print("[3/4] Replacing previously inserted KT chunks")
    con = open_db()
    placeholders = ",".join("?" * len(SOURCES_TO_REPLACE))
    old = [r[0] for r in con.execute(
        f"SELECT id FROM chunks WHERE source IN ({placeholders})", SOURCES_TO_REPLACE
    ).fetchall()]
    if old:
        ph = ",".join("?" * len(old))
        con.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({ph})", old)
        con.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({ph})", old)
        con.execute(f"DELETE FROM chunks WHERE id IN ({ph})", old)
        con.commit()
        print(f"  removed {len(old)} previous chunks")

    print("[4/4] Embedding + insert")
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
        elapsed = time.time() - t0
        rate = inserted / max(elapsed, 0.1)
        eta = (len(all_chunks) - inserted) / max(rate, 0.1)
        print(f"  batch {i//BATCH_SIZE + 1}: {inserted}/{len(all_chunks)}  {elapsed:.1f}s  eta={eta:.0f}s")

    con.execute("ANALYZE")
    con.close()
    print(f"Done. {inserted} KT chunks embedded.")


if __name__ == "__main__":
    main()
