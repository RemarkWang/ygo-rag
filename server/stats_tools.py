"""
Data-driven stats tool — 直接查 store/kt_search_target_stats.json
返回某张 KT 触发卡之后大家最常做什么（按胜率加权）。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import kt_tools

ROOT = Path(__file__).resolve().parent.parent
STATS_PATH = ROOT / "store" / "kt_search_target_stats.json"

_stats: dict | None = None


def _load() -> dict:
    global _stats
    if _stats is None:
        _stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    return _stats


def list_kt_sources() -> list[str]:
    return list(_load().keys())


def get_search_target_distribution(
    source_card: str,
    top_k: int = 8,
    only_in_set: list[str] | None = None,
) -> dict:
    """
    给定 KT 触发卡 `source_card`，返回 588 局先攻轨迹里它后续的特召/通常召唤目标分布。
    `only_in_set`: 若给出（例如当前手牌或卡组里有什么），结果会标记每个 target 是否"可达"。
    """
    normalized = kt_tools.normalize_card(source_card)
    stats = _load()
    if normalized not in stats:
        return {
            "error": f"no stats for {normalized}",
            "available_sources": list(stats.keys()),
        }
    info = stats[normalized]
    available = set(kt_tools.normalize_card(c) for c in (only_in_set or [])) if only_in_set else None
    targets = []
    for t in info["targets"][:top_k]:
        item = dict(t)
        if available is not None:
            item["reachable"] = t["target"] in available
        targets.append(item)
    return {
        "source": normalized,
        "win_total": info["win_total"],
        "lose_total": info["lose_total"],
        "win_rate_when_triggered_pct": info["win_rate_when_triggered"],
        "followup_action_types": info["followup_action_types"],
        "targets": targets,
        "note": (
            "来自 alphakt_kb/trajectory_corpus.jsonl 588 局先攻数据。"
            "win_minus_lose_pct 正值代表胜局偏好的目标。"
            "reachable=true 表示该卡在你提供的 only_in_set 中。"
        ),
    }
