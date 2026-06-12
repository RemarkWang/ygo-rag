"""
SL Policy tool — 包装 alphakt SL policy v1，给 Claude tool-use 调用。

接口：predict_kt_next_action(hand, history, field, gy, opp_card, top_k)
返回 top-k 语义动作 + 概率。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from . import kt_tools

KT_ROOT = Path("/Users/remark/Documents/游戏王/KT")
SL_DIR = KT_ROOT / "训练"
SL_MODEL = KT_ROOT / "训练/sl_policy_runs/v1_p0_win/semantic_nb_policy.json"

_policy = None


def _load_policy():
    """懒加载 MultinomialNBPolicy。"""
    global _policy
    if _policy is not None:
        return _policy
    if str(SL_DIR) not in sys.path:
        sys.path.insert(0, str(SL_DIR))
    # 必须把模块注册进 sys.modules，否则 Python 3.14 的 @dataclass 在加载期
    # 通过 cls.__module__ 反查自己时找不到自身（dynamic import 的常见坑）。
    spec = importlib.util.spec_from_file_location(
        "sl_model_v1", SL_DIR / "sl_policy" / "model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sl_model_v1"] = mod
    spec.loader.exec_module(mod)
    _policy = mod.MultinomialNBPolicy.load(SL_MODEL)
    return _policy


def _count_bucket(n: int) -> str:
    if n <= 0:
        return "0"
    if n <= 3:
        return str(n)
    return "4_plus"


def _bucket_step(step_index: int) -> str:
    if step_index < 3:
        return "0_2"
    if step_index < 6:
        return "3_5"
    if step_index < 10:
        return "6_9"
    if step_index < 15:
        return "10_14"
    if step_index < 25:
        return "15_24"
    return "25_plus"


def build_features(
    hand: list[str],
    history: list[dict],
    field: list[str],
    gy: list[str],
    opp_card: str = "NONE",
    opp_interrupt: str = "NONE",
    stage_no: int = 1,
    route_stage: str = "init",
) -> list[str]:
    """构造与 sl_policy.dataset.features_for_sample 兼容的特征。"""
    step_index = len(history)
    prev = history[-1] if history else {}
    prev2 = history[-2] if len(history) >= 2 else {}
    prev_action = (prev.get("action") or {})
    prev2_action = (prev2.get("action") or {})

    features = [
        "bias",
        f"step_bucket={_bucket_step(step_index)}",
        f"stage_no={stage_no}",
        f"route_stage={route_stage}",
        f"ns={'used' if any(h.get('action',{}).get('type')=='NORMAL_SUMMON' for h in history) else 'avail'}",
        f"hub={'None' if not any('OTM' in (h.get('action',{}).get('card') or '') or '音轨制作人' in (h.get('action',{}).get('card') or '') for h in history) else 'OTM'}",
        f"interrupted_so_far={any(h.get('opponent_action') for h in history)}",
        f"prev_type={prev_action.get('type','NONE')}",
        f"prev_card={prev_action.get('card','NONE')}",
        f"prev_meaning={prev_action.get('meaning','NONE')}",
        f"prev2_type={prev2_action.get('type','NONE')}",
        f"prev2_card={prev2_action.get('card','NONE')}",
        f"opp_interrupt={opp_interrupt}",
        f"opp_card={opp_card}",
    ]
    for c in hand:
        features.append(f"opening={c}")
    for c in field:
        features.append(f"field={c}")
    for c in gy:
        features.append(f"gy={c}")
    features.append(f"field_count={_count_bucket(len(field))}")
    features.append(f"gy_count={_count_bucket(len(gy))}")

    # history counts
    type_counts: dict[str, int] = {}
    card_counts: dict[str, int] = {}
    for h in history:
        a = h.get("action") or {}
        t = a.get("type")
        if t:
            type_counts[t] = type_counts.get(t, 0) + 1
        c = a.get("card_used") or a.get("card")
        if c:
            card_counts[c] = card_counts.get(c, 0) + 1
    for t, n in type_counts.items():
        features.append(f"hist_type={t}:{_count_bucket(n)}")
    for c, n in card_counts.items():
        features.append(f"hist_card={c}:{_count_bucket(n)}")

    return features


def parse_label(label: str) -> dict:
    parts = (label.split("|") + ["", "", "", ""])[:4]
    return {
        "action_type": parts[0],
        "card": parts[1],
        "meaning": parts[2],
        "target": parts[3],
    }


def predict_kt_next_action(
    hand: list[str],
    history: list[dict] | None = None,
    field: list[str] | None = None,
    gy: list[str] | None = None,
    opp_card: str = "NONE",
    top_k: int = 5,
) -> dict:
    """
    给定状态（开手 + 历史动作 + 场上 + 墓地 + 对方上一手卡），预测下一步语义动作 top-k。
    输入 hand 卡名会自动用 kt_tools.normalize_card 规范化为全名。
    """
    normalized_hand = [kt_tools.normalize_card(c) for c in (hand or [])]
    normalized_field = [kt_tools.normalize_card(c) for c in (field or [])]
    normalized_gy = [kt_tools.normalize_card(c) for c in (gy or [])]
    normalized_opp = kt_tools.normalize_card(opp_card) if opp_card != "NONE" else "NONE"

    policy = _load_policy()
    features = build_features(
        hand=normalized_hand,
        history=history or [],
        field=normalized_field,
        gy=normalized_gy,
        opp_card=normalized_opp,
    )
    preds = policy.predict_proba(features, top_k=top_k * 2)
    available = set(normalized_hand) | set(normalized_field)
    items = []
    for p in preds:
        parsed = parse_label(p.label)
        items.append({
            **parsed,
            "probability": round(p.probability, 4),
            "score": round(p.score, 4),
            "label_raw": p.label,
            # in_hand_or_field: 这一步的卡是否能立即执行（在手牌或场上）
            "in_hand_or_field": parsed["card"] in available,
        })

    return {
        "input": {
            "hand": normalized_hand,
            "field": normalized_field,
            "gy": normalized_gy,
            "history_len": len(history or []),
            "opp_card": normalized_opp,
        },
        "note": (
            "SL Policy v1 (MultinomialNB, 411 局胜局训练) 给出训练集分布上的"
            "下一步动作概率。注意：模型不知道当前手牌内容，可能预测出无法执行的动作；"
            "用 in_hand_or_field 字段判断是否可执行。"
        ),
        "predictions_executable": [x for x in items if x["in_hand_or_field"]][:top_k],
        "predictions_top_unfiltered": items[:top_k],
    }
