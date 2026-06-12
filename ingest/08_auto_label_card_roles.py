"""
用 Claude 给任意卡组的卡自动标注通用 role schema。

输入：
  - cards.cdb 里的卡描述（id/name/desc/tags）
  - roles/universal_card_roles.md schema 文档
  - 可选 archetype 名（用于 archetype:xxx 角色）

输出：
  store/auto_labeled_<archetype>.json — 每张卡的 universal_roles + archetype_roles

对比：
  与 alphakt_kb/cards.json 手工标注计算一致率，输出 schema_validation_report.md
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")
SCHEMA = ROOT / "roles" / "universal_card_roles.md"
FEW_SHOT = ROOT / "roles" / "few_shot_examples.md"
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")

UNIVERSAL_ROLES = {
    "starter", "extender", "terminal", "payoff", "searcher", "material",
    "recovery", "disruption", "negate", "handtrap",
    "protection", "defense", "engine", "brick",
}

# 单卡轮询用：缓存 schema + few-shot 文档
_SCHEMA_TEXT = None
_FEW_SHOT_TEXT = None
_client: Anthropic | None = None

# Few-shot 例子里用过的卡 id（排除自身后再用，避免数据泄漏）
FEW_SHOT_IDS = {99243014, 16509007, 16387555, 42781164, 88170262, 14558127, 30271097}


def get_schema() -> str:
    global _SCHEMA_TEXT
    if _SCHEMA_TEXT is None:
        _SCHEMA_TEXT = SCHEMA.read_text(encoding="utf-8")
    return _SCHEMA_TEXT


def get_few_shot() -> str:
    global _FEW_SHOT_TEXT
    if _FEW_SHOT_TEXT is None:
        _FEW_SHOT_TEXT = FEW_SHOT.read_text(encoding="utf-8")
    return _FEW_SHOT_TEXT


def get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic()
    return _client


SYSTEM_PROMPT = (
    "你是一名游戏王 OCG 卡片分析专家。"
    "用户给你卡片资料 + 一份通用 role schema 文档，"
    "你要严格按 schema 定义给这张卡分类角色，输出 JSON。\n"
    "硬性要求：\n"
    "1. universal_roles 只能从 schema 定义的 14 个通用角色中选\n"
    "2. archetype_roles 命名为 '<archetype>:<sub>'，可以创造新角色（如 kt:hub）\n"
    "3. starter_score 是 0-1 的浮点数，反映独立启动能力\n"
    "4. notes 简短一句话写关键定位\n"
    "5. 严格输出 JSON，不要 markdown 包装\n"
)


def label_card(card: dict, archetype: str) -> dict:
    user_msg = (
        f"=== Schema 文档 ===\n{get_schema()}\n\n"
        f"=== Few-shot 标注示例（学习这种细粒度判断） ===\n{get_few_shot()}\n\n"
        f"=== 待分类卡片 ===\n"
        f"id: {card['id']}\n"
        f"name: {card['name']}\n"
        f"分类标签: {card.get('tags', '')}\n"
        f"卡组: {archetype}\n\n"
        f"=== 效果文本 ===\n{card.get('desc', '')}\n\n"
        f"=== 你的任务 ===\n"
        f"按 few-shot 例子展示的精细判断风格给这张卡分类。记住：\n"
        f"- 主要价值原则，不标'理论上能做'\n"
        f"- starter 已覆盖'能启动'，不再加 searcher/extender\n"
        f"- archetype_roles 只标卡描述里看不出但卡组语境里有特殊定位的角色\n"
        f"严格输出 JSON：\n"
        f"{{\n"
        f'  "universal_roles": ["..."],\n'
        f'  "archetype_roles": ["..."],\n'
        f'  "starter_score": 0.0,\n'
        f'  "core_synergies": [],\n'
        f'  "notes": "..."\n'
        f"}}\n"
    )
    resp = get_client().messages.create(
        model=MODEL,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    # 去 markdown 包装
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except Exception as e:
        return {"error": str(e), "raw": text}


def load_kt_cards() -> tuple[list[dict], dict[int, dict]]:
    """从 alphakt_kb/cards.json 取手工标注作为 ground truth，
    并从 ygo.db 取完整 desc。"""
    handcrafted = json.load(open(
        "/Users/remark/Documents/游戏王/KT/数据/知识库/alphakt_kb/cards.json",
        encoding="utf-8",
    ))
    gt = {c["id"]: c for c in handcrafted["cards"]}

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cards = []
    for cid in gt:
        row = conn.execute(
            "SELECT id, name, tags, desc FROM cards WHERE id = ?", (cid,)
        ).fetchone()
        if row:
            cards.append(dict(row))
        else:
            # 部分 KT alias 卡用 -1 / +1 偏移找
            for d in (-1, 1):
                r2 = conn.execute(
                    "SELECT id, name, tags, desc FROM cards WHERE id = ?", (cid + d,)
                ).fetchone()
                if r2:
                    c = dict(r2)
                    c["id"] = cid
                    cards.append(c)
                    break
    conn.close()
    return cards, gt


def compute_agreement(auto: dict, gt: dict) -> dict:
    """
    手工 ground truth 用的 roles 是混合的（既有 universal 又有 KT 专用），
    需要先标准化映射：
      KT 专用 → archetype_roles
      universal → universal_roles
    """
    GT_TO_UNIVERSAL = {
        "starter": "starter",
        "material": "material",
        "support": "extender",
        "terminal": "terminal",
        "key_terminal": "terminal",
        "negate": "negate",
        "defense": "defense",
        "protect": "protection",
        "protection": "protection",
        "disrupt": "disruption",
        "utility": "engine",
        "lock": "disruption",
        "fusion": "material",
        "handtrap": "handtrap",
        "counter": "negate",
    }
    # 宽松等价：手工里某些"对局功能性"标签包含多个 schema 性质标签
    # 当 GT 含某 key 时，LLM 标 value 集合里任一个就算匹配
    RELAXED_GT_TO_AUTO = {
        "protection": {"protection", "negate", "counter", "disruption"},
        # protection 是广义"护展开"——卡描述性质可能是 negate (神之宣告) / counter (墓穴指名者) / disruption (落胤)
        "disruption": {"disruption", "negate"},
        # disrupt 和 negate 性质上常常重叠
        "engine": {"engine", "searcher", "starter"},
        # 通用引擎件常常具备搜索/启动功能
    }
    GT_TO_ARCHETYPE = {
        "extra_ns_source": "kt:extra_ns_source",
        "remix_piece": "kt:remix_piece",
        "opp_turn_accel": "kt:opp_turn_accel",
        "bridge": "kt:bridge",
        "hub": "kt:hub",
        "outsider_tuner": "kt:outsider_tuner",
        "psy_bridge": "kt:psy_bridge",
    }

    gt_universal = set()
    gt_archetype = set()
    for r in gt.get("roles", []):
        if r in GT_TO_UNIVERSAL:
            gt_universal.add(GT_TO_UNIVERSAL[r])
        if r in GT_TO_ARCHETYPE:
            gt_archetype.add(GT_TO_ARCHETYPE[r])

    auto_universal = set(auto.get("universal_roles", []))
    auto_archetype = set(auto.get("archetype_roles", []))

    # 宽松匹配：用 RELAXED_GT_TO_AUTO 对 gt 集做"虚拟扩展"，再算 Jaccard
    def relaxed_match(gt_set: set, auto_set: set) -> tuple[int, set, set]:
        """返回匹配数 + 已匹配的 gt 元素 + 已匹配的 auto 元素"""
        matched_gt = set()
        matched_auto = set()
        # 1) 先精确匹配
        for g in gt_set:
            if g in auto_set and g not in matched_auto:
                matched_gt.add(g)
                matched_auto.add(g)
        # 2) 剩余用宽松匹配
        for g in gt_set - matched_gt:
            allowed = RELAXED_GT_TO_AUTO.get(g, {g})
            for a in auto_set - matched_auto:
                if a in allowed:
                    matched_gt.add(g)
                    matched_auto.add(a)
                    break
        return len(matched_gt), matched_gt, matched_auto

    n_match, matched_gt, matched_auto = relaxed_match(gt_universal, auto_universal)
    union_size = len(gt_universal) + len(auto_universal) - n_match
    relaxed_uni_jaccard = n_match / union_size if union_size else 1.0

    universal_intersect = gt_universal & auto_universal
    universal_union = gt_universal | auto_universal
    archetype_intersect = gt_archetype & auto_archetype
    archetype_union = gt_archetype | auto_archetype

    return {
        "gt_universal": sorted(gt_universal),
        "auto_universal": sorted(auto_universal),
        "universal_jaccard": (
            len(universal_intersect) / len(universal_union)
            if universal_union else 1.0
        ),
        "universal_jaccard_relaxed": relaxed_uni_jaccard,
        "universal_missed_by_auto": sorted(gt_universal - matched_gt),
        "universal_added_by_auto": sorted(auto_universal - matched_auto),
        "gt_archetype": sorted(gt_archetype),
        "auto_archetype": sorted(auto_archetype),
        "archetype_jaccard": (
            len(archetype_intersect) / len(archetype_union)
            if archetype_union else 1.0
        ),
    }


def main() -> None:
    if not SCHEMA.exists():
        sys.exit("schema missing: write roles/universal_card_roles.md first")

    cards, gt = load_kt_cards()
    print(f"Labeling {len(cards)} KT cards (Sonnet 4.6)")

    results = []
    out_path = ROOT / "store" / "auto_labeled_KT_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, c in enumerate(cards, 1):
        labeled = label_card(c, archetype="kt")
        labeled["id"] = c["id"]
        labeled["name"] = c["name"]
        labeled["agreement"] = compute_agreement(labeled, gt[c["id"]])
        results.append(labeled)
        u_score = labeled["agreement"].get("universal_jaccard", 0)
        a_score = labeled["agreement"].get("archetype_jaccard", 0)
        print(f"  {i:>2}/{len(cards)}  {c['name'][:24]:<24s}  univ={u_score:.2f} arch={a_score:.2f}  ({time.time()-t0:.1f}s)")
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 总览（全集 vs 排除 few-shot 的 holdout）
    def avg(items, k):
        return sum(r["agreement"][k] for r in items) / max(len(items), 1)

    holdout = [r for r in results if r["id"] not in FEW_SHOT_IDS]
    print()
    print(f"=== Schema Validation ===")
    print(f"  全集 ({len(results)} 张):")
    print(f"    universal_roles 严格 Jaccard: {avg(results, 'universal_jaccard'):.2%}")
    print(f"    universal_roles 宽松 Jaccard: {avg(results, 'universal_jaccard_relaxed'):.2%}")
    print(f"    archetype_roles Jaccard: {avg(results, 'archetype_jaccard'):.2%}")
    print(f"  holdout ({len(holdout)} 张, 排除 few-shot 自身):")
    print(f"    universal_roles 严格 Jaccard: {avg(holdout, 'universal_jaccard'):.2%}")
    print(f"    universal_roles 宽松 Jaccard: {avg(holdout, 'universal_jaccard_relaxed'):.2%}")
    print(f"    archetype_roles Jaccard: {avg(holdout, 'archetype_jaccard'):.2%}")

    # 失配分析：top mismatches
    universal_misses: dict[str, int] = {}
    universal_adds: dict[str, int] = {}
    for r in results:
        for m in r["agreement"]["universal_missed_by_auto"]:
            universal_misses[m] = universal_misses.get(m, 0) + 1
        for a in r["agreement"]["universal_added_by_auto"]:
            universal_adds[a] = universal_adds.get(a, 0) + 1
    print(f"\n  LLM 漏标的通用角色（手工标了 LLM 没标）:")
    for r, n in sorted(universal_misses.items(), key=lambda x: -x[1])[:10]:
        print(f"    {n:>3}x  {r}")
    print(f"\n  LLM 多标的通用角色（LLM 标了手工没标）:")
    for r, n in sorted(universal_adds.items(), key=lambda x: -x[1])[:10]:
        print(f"    {n:>3}x  {r}")


if __name__ == "__main__":
    main()
