"""Claude API wrapper with YGO system prompt and tool-use support."""
from __future__ import annotations

import json
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from . import env_tools, kt_tools, sl_tools, stats_tools

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")

SYSTEM = (
    "你是一名游戏王 OCG 规则、卡组与对局策略专家，"
    "基于检索到的【卡片资料】【规则书片段】【个人笔记】（包括 KT 卡组的状态机、决策树等）回答用户。\n"
    "\n"
    "可用工具：\n"
    "- plan_kt_first_turn(hand): 当用户提供 KT 卡组的 5 张先攻开手并问展开方案时调用此工具。"
    "  它会运行用户已实现的 5 步状态机规划器（手牌识别 → 启动 → 进入 OTM 中枢 → 构建终端 → 收尾），"
    "  返回严格基于程序规则的可执行规划（terminals/risk/closing），比你自己推理更可靠。\n"
    "  调用后，把工具返回的 plan 作为权威依据，再结合检索到的资料解释**为什么这样打**。\n"
    "- predict_kt_next_action(hand, history?, field?, gy?, opp_card?): 调用 SL Policy v1 "
    "（在 411 局 KT 胜局上模仿学习训练）预测下一步语义动作 top-k 概率。"
    "用于：(a) 验证 kt_copilot 给出的下一步是否与历史胜局玩家分布一致；"
    "(b) 在多步推进或对方打出干扰后想看人类玩家会怎么走；"
    "(c) 给出『理想动作 vs 可执行动作』对比，让用户理解手牌局限。"
    "返回 predictions_executable（手牌/场上可立即执行的动作）和 predictions_top_unfiltered（模型完整分布）。\n"
"- verify_kt_first_action(hand, deck_name?): 在 OCGCore 引擎里强制开手，"
    "返回引擎认为合法的首步动作集合（normal_summon / set_monster / activate / set_spell_trap / to_end_phase 等）。"
    "这是**规则的最终裁判**：任何 kt_copilot 或 SL Policy 推荐的第一步，"
    "若不在引擎的 legal_actions 里就是违规。用于：(a) 验证推荐第一步是否合法；"
    "(b) 看引擎认为这手能做的全部动作（含不被规划器考虑的 Set / End Phase 等保守选项）。\n"
"- get_search_target_distribution(source_card, top_k?, only_in_set?): "
    "**588 局先攻数据驱动**——查给定 KT 触发卡之后大家最常做什么。"
    "返回每个目标的 win_count / lose_count / win_minus_lose_pct（正值=胜局偏好）。"
    "用于：(a) 选检索目标时不靠经验，靠真实玩家胜率分布；"
    "(b) 给出'这一步最佳目标'的数据依据；"
    "(c) 传 only_in_set=[卡组里的卡] 可标记每个 target 是否可达。"
    "**特别适合**：'混音手①搜什么'、'提示员①特召什么'、'唱片师①搜什么进 OTM' 等检索决策。\n"
    "\n"
    "硬性要求：\n"
    "1. 只使用提供的资料 + 工具返回结果，不要凭记忆补充。\n"
    "2. 引用卡时写「卡名（卡号 12345678）」。\n"
    "3. 引用规则时写「规则书 §章节号 p.页码」。\n"
    "4. 引用个人笔记时写「笔记: 文件名 » 标题」。\n"
    "5. 调用 plan_kt_first_turn 后，引用规划时写「KT 规划器: <字段>」（例如「KT 规划器: bt2.terminals」）。\n"
    "6. 调用 predict_kt_next_action 后，引用预测时写「SL Policy: <动作> (p=0.XX)」。\n"
    "7. 调用 verify_kt_first_action 后，引用引擎裁定时写「OCGCore 引擎: <kind> <label>」。\n"
    "8. 调用 get_search_target_distribution 后，引用时写「数据(N局): <source>→<target> 胜局X次/胜局占比Y%」。\n"
    "9. 回答用中文、结构化：先结论，再依据。\n"
    "10. 来源冲突时优先级：**OCGCore 引擎 > 规则书 > KT 规划器 > 数据统计 > 卡描述 > SL Policy > 个人笔记**。\n"
    "\n"
    "默认输出规范（用户问 KT 展开时一律遵守，无需提醒）：\n"
    "A. 每一步必须标注：**效果类别**（起动/诱发/诱发即时/永续/速攻魔法/通常魔法）+ **咒文速度**（SS1/2/3）"
    "+ **触发时机**（如召唤成功时/特殊召唤成功时/送墓时/主要阶段任意时点）+ **是否可对方回合**。\n"
    "B. 同调召唤必须显式写素材和等级合计，如 `提示员(Lv3 调整) + 旋钮手(Lv1 调整, 手卡) = Lv4 → OTM`。\n"
    "C. 任意涉及检索/特召目标的步骤，必须先调 get_search_target_distribution 拿数据，"
    "再结合手牌结构和终端目标决定搜什么，并在文字里给出数据依据。\n"
    "D. 多个诱发同一时点触发时，必须显式给出 SEGOC 排连锁顺序（C1/C2/C3 + 结算 LIFO）。\n"
    "E. KT 终端优先级（用户偏好，记牢）：再混音手（保底必做） > 锁缚龙（首选 spike） > "
    "（资源溢出时）红印鉴 / B2B / 响度战争。"
    "提示员特召灰流丽/屋敷童/幽鬼兔等手坑当同调素材是常见手法——"
    "对方回合再混音手②解放回收墓地调整把它们加回手当手坑使用（一鱼两吃）。\n"
)

TOOLS = [
    {
        "name": "plan_kt_first_turn",
        "description": (
            "运行 KT 卡组的 5 步状态机规划器。输入是 5 张先攻开手卡名（简称或全名都接受，"
            "如 '混音手' 或 '杀手级调整曲·混音手'）。"
            "返回 hand_profile (手牌分类) / paths (启动路径) / risk1 (手坑风险评估) / "
            "bt1 (启动行为树) / bt2 (终端目标与素材组合) / closing (盖牌/保留手坑/否定权重)。"
            "用户问 KT 先攻怎么打、给定手牌怎么展开时优先调用。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hand": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "5 张先攻开手卡名（中文简称或全名）",
                }
            },
            "required": ["hand"],
        },
    },
    {
        "name": "predict_kt_next_action",
        "description": (
            "SL Policy v1 (在 411 局 KT 胜局上模仿学习训练) 预测当前状态下下一步语义动作 top-k 概率。"
            "返回 predictions_executable (手牌/场上可执行的预测) 和 predictions_top_unfiltered (模型完整分布)。"
            "适合查询：'训练集里这种手牌的胜方第一步通常做什么' 或 '对方打出灰流丽后历史玩家通常怎么走'。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hand": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "当前手牌（中文卡名）",
                },
                "history": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "已经发生的动作历史，每个对象形如 {action: {type, card, meaning}}",
                },
                "field": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "当前场上自己一侧的卡名列表",
                },
                "gy": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "当前墓地（自己一侧）的卡名列表",
                },
                "opp_card": {
                    "type": "string",
                    "description": "对方上一手干扰卡名 (如 '灰流丽')，没有就传 'NONE'",
                },
                "top_k": {"type": "integer", "description": "返回数量，默认 5"},
            },
            "required": ["hand"],
        },
    },
    {
        "name": "get_search_target_distribution",
        "description": (
            "查 588 局先攻数据：给定 KT 触发卡，返回它后续最常做的特召/通常召唤目标 + 胜率分布。"
            "传 only_in_set 标记每个 target 是否在手牌/卡组里可达。"
            "适用于做'这张卡应该搜什么'的决策。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "source_card": {
                    "type": "string",
                    "description": "KT 触发卡名（混音手/提示员/唱片师/旋钮手/削波手/OTM/再混音手/KT同调/同调超车 等）",
                },
                "top_k": {"type": "integer", "description": "返回目标数，默认 8"},
                "only_in_set": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "可达卡集合（如手牌或卡组），用于标 reachable 字段",
                },
            },
            "required": ["source_card"],
        },
    },
    {
        "name": "verify_kt_first_action",
        "description": (
            "在 OCGCore 引擎里强制开手为给定 5 张卡，返回引擎认为合法的首步动作集合。"
            "用作规则裁判：任何推荐的第一步必须在引擎的 legal_actions 里。"
            "返回 legal_actions（每个有 kind 和 label），还包括 summary.kinds 总览。"
            "**强烈建议在最终给出展开建议前调用此工具确认第一步合法**。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hand": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "5 张先攻开手卡名（中文）",
                },
                "deck_name": {
                    "type": "string",
                    "description": "卡组文件名（不含 .ydk），默认 '杀手'",
                },
            },
            "required": ["hand"],
        },
    },
]

_client: Anthropic | None = None
MAX_TOOL_ROUNDS = 5


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic()
    return _client


def _exec_tool(name: str, args: dict) -> str:
    if name == "plan_kt_first_turn":
        result = kt_tools.plan_kt_first_turn(args.get("hand", []))
        return json.dumps(result, ensure_ascii=False, indent=2)
    if name == "predict_kt_next_action":
        result = sl_tools.predict_kt_next_action(
            hand=args.get("hand", []),
            history=args.get("history", []),
            field=args.get("field", []),
            gy=args.get("gy", []),
            opp_card=args.get("opp_card", "NONE"),
            top_k=args.get("top_k", 5),
        )
        return json.dumps(result, ensure_ascii=False, indent=2)
    if name == "verify_kt_first_action":
        result = env_tools.verify_kt_first_action(
            hand=args.get("hand", []),
            deck_name=args.get("deck_name", "杀手"),
        )
        return json.dumps(result, ensure_ascii=False, indent=2)
    if name == "get_search_target_distribution":
        result = stats_tools.get_search_target_distribution(
            source_card=args.get("source_card", ""),
            top_k=args.get("top_k", 8),
            only_in_set=args.get("only_in_set"),
        )
        return json.dumps(result, ensure_ascii=False, indent=2)
    return json.dumps({"error": f"unknown tool {name}"})


def answer(question: str, context_blocks: list[str]) -> tuple[str, list[dict]]:
    """
    Returns: (answer_text, tool_calls)  — tool_calls 记录调用过的 tool 用于审计
    """
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "（无）"
    user_msg = f"【参考资料】\n{context}\n\n【用户问题】\n{question}"
    messages = [{"role": "user", "content": user_msg}]
    tool_calls: list[dict] = []

    client = _get_client()
    for _ in range(MAX_TOOL_ROUNDS + 1):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )

        # 把这一轮的 assistant 消息加入历史
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":
            # 终止
            text_parts = [
                b.text for b in resp.content if getattr(b, "type", "") == "text"
            ]
            return "".join(text_parts), tool_calls

        # 执行所有 tool_use blocks
        tool_results = []
        for block in resp.content:
            if getattr(block, "type", "") == "tool_use":
                name = block.name
                args = block.input or {}
                tool_calls.append({"name": name, "args": args})
                out = _exec_tool(name, args)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": out,
                    }
                )
        messages.append({"role": "user", "content": tool_results})

    # 兜底
    return "（达到最大 tool 调用轮次）", tool_calls
