"""
KT planner tools — 包装 /Users/remark/Documents/游戏王/KT/脚本/kt_copilot.run
供 Claude 通过 tool-use 调用。

只暴露一个公开接口：plan_kt_first_turn(hand) -> dict
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

KT_SCRIPTS = Path("/Users/remark/Documents/游戏王/KT/脚本")

# 用户简称 → KT 全名
SHORT_TO_FULL = {
    # KT 本家怪
    "旋钮手": "杀手级调整曲·旋钮手",
    "混音手": "杀手级调整曲·混音手",
    "削波手": "杀手级调整曲·削波手",
    "唱片师": "杀手级调整曲·唱片师",
    "提示员": "杀手级调整曲·提示员",
    # KT 同调终端
    "音轨制作人": "杀手级调整曲·音轨制作人",
    "OTM": "杀手级调整曲·音轨制作人",
    "再混音手": "杀手级调整曲·再混音手",
    "红印鉴唱片师": "杀手级调整曲·红印鉴唱片师",
    "红印鉴": "杀手级调整曲·红印鉴唱片师",
    "噼啪削波手": "杀手级调整曲·噼啪削波手",
    "响度战争": "杀手级调整曲响度战争",
    "B2B": "杀手级调整曲 B2B",
    "锁缚龙": "锁缚龙 锁镰",
    "锁缚龙锁镰": "锁缚龙 锁镰",
    # KT 魔法
    "KT同调": "杀手级调整曲同调",
    "播放列表": "杀手级调整曲播放列表",
    "点唱机酒吧": '点唱机酒吧"杀手级调整曲"',
    # 通常手坑/泛用
    "天救龙": "调和之天救龙",
    "调和天救龙": "调和之天救龙",
}

KT_CANONICAL = {
    "杀手级调整曲·旋钮手", "杀手级调整曲·混音手", "杀手级调整曲·削波手",
    "杀手级调整曲·唱片师", "杀手级调整曲·提示员",
    "杀手级调整曲·音轨制作人", "杀手级调整曲·再混音手",
    "杀手级调整曲·红印鉴唱片师", "杀手级调整曲·噼啪削波手",
    "杀手级调整曲响度战争", "杀手级调整曲 B2B", "锁缚龙 锁镰",
    "杀手级调整曲同调", "杀手级调整曲播放列表",
    '点唱机酒吧"杀手级调整曲"',
    "同调超车", "调和之天救龙", "效果遮蒙者", "灰流丽", "无限泡影",
    "增殖的G", "幽鬼兔", "屋敷童",
}


def normalize_card(name: str) -> str:
    name = name.strip().replace("（", "(").replace("）", ")")
    if name in KT_CANONICAL:
        return name
    if name in SHORT_TO_FULL:
        return SHORT_TO_FULL[name]
    # KT 简称兜底：尝试加前缀
    candidate = f"杀手级调整曲·{name}"
    if candidate in KT_CANONICAL:
        return candidate
    # 后缀匹配
    for canon in KT_CANONICAL:
        if canon.endswith(name) or name in canon:
            return canon
    return name  # 原样返回（可能是泛用卡）


def normalize_hand(hand: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """returns (normalized_hand, [(original, normalized) for changed])"""
    changes = []
    out = []
    for c in hand:
        n = normalize_card(c)
        if n != c:
            changes.append((c, n))
        out.append(n)
    return out, changes


_run_fn = None


def _load_kt_copilot():
    """懒加载 kt_copilot.run，避免 import 时阻塞 server 启动。"""
    global _run_fn
    if _run_fn is not None:
        return _run_fn
    if str(KT_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(KT_SCRIPTS))
    # 直接 import kt_copilot
    spec = importlib.util.spec_from_file_location(
        "kt_copilot", KT_SCRIPTS / "kt_copilot.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _run_fn = mod.run
    return _run_fn


def plan_kt_first_turn(hand: list[str]) -> dict:
    """
    输入: 5 张手牌的卡名（简称或全名都接受）
    输出: kt_copilot 完整 5 步状态机规划 + 卡名规范化变更记录
    """
    if not hand:
        return {"error": "empty hand"}
    if len(hand) > 7:
        return {"error": f"too many cards ({len(hand)}), expected 5–6"}
    normalized, changes = normalize_hand(hand)

    run = _load_kt_copilot()
    try:
        result = run(normalized, show=False)
    except Exception as e:
        return {
            "error": f"kt_copilot.run failed: {e}",
            "input_hand": hand,
            "normalized_hand": normalized,
        }

    # 把结果转 JSON-safe
    try:
        json.dumps(result)
        safe = result
    except TypeError:
        safe = json.loads(json.dumps(result, default=str))

    return {
        "input_hand": hand,
        "normalized_hand": normalized,
        "name_changes": [{"from": a, "to": b} for a, b in changes],
        "plan": safe,
    }
