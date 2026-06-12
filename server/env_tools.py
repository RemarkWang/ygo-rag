"""
OCGCore env tool — 验证给定手牌下 OCGCore 引擎认为的合法首步动作。

接口：verify_kt_first_action(hand, deck_name) -> {hand, legal_actions, ground_truth_recommendations}

不实现完整 plan 校验（需要 semantic-action↔selector adapter，工作量太大）。
当前 mini 版只验证「第一步是否合法」。
"""
from __future__ import annotations

import importlib.util
import os
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv

from . import kt_tools

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

KT_ROOT = Path("/Users/remark/Documents/游戏王/KT")
KT_ENV_DIR = KT_ROOT / "环境"
DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")

_env_mod = None
_loader_mod = None
_constants_mod = None


def _ensure_env_imported():
    """KT/环境 是一个 package 'kt_ocgcore_env'，正常 sys.path 导入即可。"""
    global _env_mod, _loader_mod, _constants_mod
    if _env_mod is not None:
        return
    if str(KT_ENV_DIR) not in sys.path:
        sys.path.insert(0, str(KT_ENV_DIR))
    from kt_ocgcore_env import env as env_mod
    from kt_ocgcore_env import ydk_loader as loader_mod
    from kt_ocgcore_env import constants as constants_mod
    _env_mod = env_mod
    _loader_mod = loader_mod
    _constants_mod = constants_mod


def _name_to_id(name: str) -> int | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT id FROM cards WHERE name = ? LIMIT 1", (name,)
        ).fetchone()
    return row[0] if row else None


def _resolve_card_ids(hand: list[str]) -> tuple[list[int], list[tuple[str, str]], list[str]]:
    """returns (ids, name_changes, unresolved_names)."""
    ids: list[int] = []
    changes: list[tuple[str, str]] = []
    unresolved: list[str] = []
    for raw in hand:
        full = kt_tools.normalize_card(raw)
        if full != raw:
            changes.append((raw, full))
        cid = _name_to_id(full)
        if cid is None:
            # 再 try 简称版（万一规范化错了）
            cid = _name_to_id(raw)
        if cid is None:
            unresolved.append(raw)
        else:
            ids.append(cid)
    return ids, changes, unresolved


def verify_kt_first_action(
    hand: list[str], deck_name: str = "杀手"
) -> dict:
    """
    在 OCGCore 引擎里强制开手为 `hand`，跑到 P0 第一个 SELECT_IDLECMD，
    返回引擎认为的所有合法动作。

    用法：让 Claude 验证 kt_copilot 推荐的第一步（如「NS 提示员」）
    是否在引擎认为的合法动作集合中。
    """
    _ensure_env_imported()
    card_ids, name_changes, unresolved = _resolve_card_ids(hand)
    if unresolved:
        return {
            "error": f"unresolved card names: {unresolved}",
            "hand_input": hand,
            "name_changes": [{"from": a, "to": b} for a, b in name_changes],
        }
    if len(card_ids) != 5:
        return {
            "error": f"need exactly 5 cards, got {len(card_ids)}",
            "hand_input": hand,
            "resolved_ids": card_ids,
        }

    deck = _loader_mod.load_ydk(_loader_mod.resolve_ydk(deck_name))
    try:
        main0 = _loader_mod.build_main_with_opening(deck.main, card_ids)
    except ValueError as e:
        return {
            "error": f"deck {deck_name} does not contain opening: {e}",
            "hand_input": hand,
            "resolved_ids": card_ids,
        }

    env = _env_mod.KTOcgCoreEnv()
    try:
        obs = env.reset(
            seed=0,
            main0=main0,
            extra0=list(deck.extra),
            main1=list(deck.main),
            extra1=list(deck.extra),
            shuffle=False,
        )
        # 开局可能先弹 SELECT_CHAIN / EFFECTYN / OPTION 等优先权窗口，
        # 用 SafeDefaultResponder（默认 skip / no）推进直到首个 IDLECMD。
        responder = _env_mod.SafeDefaultResponder()
        for _ in range(50):
            if obs.ended:
                break
            if obs.pending_msg_type == _constants_mod.MSG_SELECT_IDLECMD:
                break
            if not obs.waiting:
                obs = env.run_until_wait()
                continue
            r = responder.response_for(obs)
            obs = env.step(r)
        if obs.pending_msg_type != _constants_mod.MSG_SELECT_IDLECMD:
            return {
                "error": f"env did not reach IDLECMD after recovery; final pending={obs.pending_msg_type}",
                "hand_input": hand,
            }

        actions = env.legal_actions(obs)
        resolved_hand = [
            {"code": c.get("code"), "name": c.get("name")}
            for c in obs.cards.get("p0_hand", [])
        ]
        legal_actions = []
        for a in actions:
            legal_actions.append({
                "kind": a.kind,
                "label": a.label,
            })
        return {
            "deck": deck_name,
            "hand_input": hand,
            "name_changes": [{"from": a, "to": b} for a, b in name_changes],
            "resolved_hand": resolved_hand,
            "legal_actions": legal_actions,
            "summary": {
                "kinds": sorted(set(a["kind"] for a in legal_actions)),
                "total": len(legal_actions),
            },
        }
    finally:
        env.close()
