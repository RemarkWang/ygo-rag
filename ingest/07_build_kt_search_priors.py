"""
从 trajectory_corpus.jsonl 计算「KT 触发卡 → 下一步特召/通常召唤目标」分布。

为每张 KT 源卡输出：
  - 胜局后续目标 top-k (count + %)
  - 败局后续目标 top-k 对照
  - 跟进动作类型分布 (SS/NS/SYNCHRO)
  - 净胜率指标（target 在胜局中出现频率 - 在败局中的频率，正值代表胜局偏好）

产物：
  store/kt_search_target_stats.json    供 stats_tools 查表
  ygo.db chunks (source=kt-search-stats)  供 RAG 召回
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import jieba
import sqlite_vec
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CORPUS = Path("/Users/remark/Documents/游戏王/KT/数据/知识库/alphakt_kb/trajectory_corpus.jsonl")
DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")
STATS_JSON = ROOT / "store" / "kt_search_target_stats.json"
JIEBA_DICT = ROOT / "store" / "jieba_userdict.txt"
EMBED_MODEL = "text-embedding-3-large"

SOURCE_MEANINGS = {"SEARCH_KEY_PIECE", "EXTEND_RESOURCE", "STARTER_ACTIVATION"}
TARGET_TYPES = {"SPECIAL_SUMMON", "NORMAL_SUMMON", "SYNCHRO_SUMMON"}

KT_SOURCES = {
    "杀手级调整曲·混音手", "杀手级调整曲·提示员", "杀手级调整曲·唱片师",
    "杀手级调整曲·旋钮手", "杀手级调整曲·削波手",
    "杀手级调整曲·音轨制作人", "杀手级调整曲·再混音手",
    "杀手级调整曲·红印鉴唱片师", "杀手级调整曲 B2B",
    "杀手级调整曲响度战争", "锁缚龙 锁镰",
    "杀手级调整曲同调", "同调超车",
    '点唱机酒吧"杀手级调整曲"',
}


def compute_stats() -> dict:
    games = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines()]

    src_win: dict[str, Counter] = defaultdict(Counter)
    src_lose: dict[str, Counter] = defaultdict(Counter)
    src_followup_type: dict[str, Counter] = defaultdict(Counter)
    # 还要按手牌结构统计：source 触发时，开手里是否带某些 starter
    # 简化：先做全局分布，后续可加 conditioning

    for g in games:
        traj = g.get("trajectory", [])
        outcome = g.get("outcome", "")
        opening = set(g.get("opening_hand", []))
        for i, step in enumerate(traj):
            a = step.get("action", {})
            if (a.get("type") in {"EFFECT_ACTIVATE", "SPELL_ACTIVATE"}
                    and a.get("meaning") in SOURCE_MEANINGS):
                source = a.get("card_used") or a.get("card")
                if source not in KT_SOURCES:
                    continue
                # 后续 5 步内的第一个 SUMMON
                for j in range(i + 1, min(i + 5, len(traj))):
                    next_a = traj[j].get("action", {})
                    next_type = next_a.get("type", "")
                    next_card = next_a.get("card_used") or next_a.get("card")
                    if next_type in TARGET_TYPES and next_card and next_card != source:
                        if outcome == "P0_win":
                            src_win[source][next_card] += 1
                        else:
                            src_lose[source][next_card] += 1
                        src_followup_type[source][next_type] += 1
                        break

    out: dict[str, dict] = {}
    for src in sorted(set(src_win) | set(src_lose),
                       key=lambda s: -sum(src_win[s].values())):
        win_total = sum(src_win[src].values())
        lose_total = sum(src_lose[src].values())
        if win_total + lose_total < 5:
            continue
        # 净胜率指标：胜局占比 - 败局占比，正值 = 胜局偏好
        all_targets = set(src_win[src]) | set(src_lose[src])
        scored = []
        for tgt in all_targets:
            wn = src_win[src][tgt]
            ln = src_lose[src][tgt]
            wp = wn / max(win_total, 1)
            lp = ln / max(lose_total, 1)
            scored.append({
                "target": tgt,
                "win_count": wn,
                "lose_count": ln,
                "win_pct": round(wp * 100, 1),
                "lose_pct": round(lp * 100, 1),
                "win_minus_lose_pct": round((wp - lp) * 100, 1),
            })
        # 按胜局次数排
        scored.sort(key=lambda x: -x["win_count"])
        out[src] = {
            "win_total": win_total,
            "lose_total": lose_total,
            "win_rate_when_triggered": round(win_total / max(win_total + lose_total, 1) * 100, 1),
            "followup_action_types": dict(src_followup_type[src].most_common()),
            "targets": scored,
        }
    return out


def stats_to_markdown(source: str, info: dict) -> str:
    lines = [f"# KT 触发卡数据：{source}", ""]
    lines.append(
        f"588 局先攻轨迹中，**{source}** 作为检索/启动源出现：胜局 {info['win_total']} 次，"
        f"败局 {info['lose_total']} 次（触发后胜率 {info['win_rate_when_triggered']}%）。"
    )
    lines.append("")
    lines.append(f"## 跟进动作类型分布")
    for t, n in info["followup_action_types"].items():
        lines.append(f"- {t}: {n}")
    lines.append("")
    lines.append("## 后续目标 top-10（按胜局次数排序）")
    lines.append("")
    lines.append("| 目标卡 | 胜局次数 | 胜局占比 | 败局占比 | Δ(胜-败) | 信号 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for t in info["targets"][:10]:
        delta = t["win_minus_lose_pct"]
        signal = "🟢 强胜局偏好" if delta >= 5 else "🟡" if delta >= 0 else "🔴 败局偏好"
        lines.append(
            f"| {t['target']} | {t['win_count']} | {t['win_pct']}% | "
            f"{t['lose_pct']}% | {delta:+.1f}% | {signal} |"
        )
    lines.append("")
    # 找出胜局信号最强的 top-3
    by_signal = sorted(info["targets"], key=lambda x: -x["win_minus_lose_pct"])[:3]
    lines.append("## 关键胜率信号")
    for t in by_signal:
        if t["win_count"] < 5:
            continue
        lines.append(
            f"- **{t['target']}**: 胜局占比 {t['win_pct']}% vs 败局 {t['lose_pct']}% "
            f"(Δ {t['win_minus_lose_pct']:+.1f}%)"
        )
    return "\n".join(lines)


def open_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    return con


def tokenize_zh(text: str) -> str:
    return " ".join(jieba.cut(text, cut_all=False)) if text else ""


def main() -> None:
    if not CORPUS.exists():
        sys.exit(f"corpus not found: {CORPUS}")
    if JIEBA_DICT.exists():
        jieba.load_userdict(str(JIEBA_DICT))

    print("[1/3] Computing stats from 588 trajectory games")
    stats = compute_stats()
    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {len(stats)} KT source cards analyzed -> {STATS_JSON}")

    chunks = []
    for src, info in stats.items():
        chunks.append({
            "section": f"alphakt 统计 » {src}",
            "page": 0,
            "content": stats_to_markdown(src, info),
        })

    print(f"[2/3] Building {len(chunks)} chunks")
    con = open_db()
    # 清旧
    old = [r[0] for r in con.execute(
        "SELECT id FROM chunks WHERE source='kt-search-stats'"
    ).fetchall()]
    if old:
        ph = ",".join("?" * len(old))
        con.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({ph})", old)
        con.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({ph})", old)
        con.execute(f"DELETE FROM chunks WHERE id IN ({ph})", old)
        con.commit()
        print(f"  removed {len(old)} previous chunks")

    print(f"[3/3] Embedding + insert")
    client = OpenAI()
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=[c["content"] for c in chunks],
        encoding_format="float",
    )
    for c, d in zip(chunks, resp.data):
        cur = con.execute(
            "INSERT INTO chunks (source, section, page, content, char_len) "
            "VALUES (?,?,?,?,?)",
            ("kt-search-stats", c["section"], c["page"], c["content"], len(c["content"])),
        )
        rid = cur.lastrowid
        con.execute(
            "INSERT INTO chunks_fts (rowid, content) VALUES (?,?)",
            (rid, tokenize_zh(c["content"])),
        )
        con.execute(
            "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
            (rid, sqlite_vec.serialize_float32(d.embedding)),
        )
    con.commit()
    con.close()
    print(f"Done. {len(chunks)} KT search-prior chunks embedded.")


if __name__ == "__main__":
    main()
