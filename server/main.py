"""FastAPI entrypoint. Phase 2: cards FTS + rulebook hybrid (FTS + vector)."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import claude_client, env_tools, kt_tools, retrieval, sl_tools, stats_tools

app = FastAPI(title="ygo-rag", version="0.2.0")


class ChatRequest(BaseModel):
    question: str
    card_k: int = 5
    rule_k: int = 6


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    hits = retrieval.search_cards(req.query, limit=req.top_k)
    return {
        "query": req.query,
        "hits": [
            {"id": h.id, "name": h.name, "tags": h.tags, "score": h.score}
            for h in hits
        ],
    }


@app.post("/rules")
def rules(req: SearchRequest) -> dict:
    """规则书混合检索（FTS5 + 向量 RRF 融合）"""
    hits = retrieval.search_rules_hybrid(req.query, limit=req.top_k)
    return {
        "query": req.query,
        "hits": [
            {
                "section": h.tags,
                "page": h.id,
                "score": h.score,
                "preview": h.desc[:160],
            }
            for h in hits
        ],
    }


class PlanKtRequest(BaseModel):
    hand: list[str]


@app.post("/plan_kt")
def plan_kt(req: PlanKtRequest) -> dict:
    """直接调用 kt_copilot.run，返回完整 5 步状态机规划。"""
    return kt_tools.plan_kt_first_turn(req.hand)


class PredictSlRequest(BaseModel):
    hand: list[str]
    history: list[dict] = []
    field: list[str] = []
    gy: list[str] = []
    opp_card: str = "NONE"
    top_k: int = 5


class SearchPriorsRequest(BaseModel):
    source_card: str
    top_k: int = 8
    only_in_set: list[str] | None = None


@app.post("/search_priors")
def search_priors(req: SearchPriorsRequest) -> dict:
    """588 局先攻轨迹数据：某张 KT 触发卡之后最常出的目标分布。"""
    return stats_tools.get_search_target_distribution(
        req.source_card, top_k=req.top_k, only_in_set=req.only_in_set
    )


class VerifyKtRequest(BaseModel):
    hand: list[str]
    deck_name: str = "杀手"


@app.post("/verify_kt")
def verify_kt(req: VerifyKtRequest) -> dict:
    """跑 OCGCore env，返回引擎认为合法的首步动作（ground truth）。"""
    return env_tools.verify_kt_first_action(req.hand, deck_name=req.deck_name)


@app.post("/predict_sl")
def predict_sl(req: PredictSlRequest) -> dict:
    """SL Policy v1 (411 局胜局训练) → 下一步动作 top-k 概率。"""
    return sl_tools.predict_kt_next_action(
        hand=req.hand,
        history=req.history,
        field=req.field,
        gy=req.gy,
        opp_card=req.opp_card,
        top_k=req.top_k,
    )


@app.get("/cards/{card_id}")
def get_card(card_id: int) -> dict:
    hit = retrieval.get_card(card_id)
    if hit is None:
        raise HTTPException(404, f"card {card_id} not found")
    return {"id": hit.id, "name": hit.name, "tags": hit.tags, "desc": hit.desc}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    hits = retrieval.retrieve_for_chat(
        req.question, card_k=req.card_k, rule_k=req.rule_k
    )
    blocks = [h.to_context_block() for h in hits]
    answer_text, tool_calls = claude_client.answer(req.question, blocks)
    return {
        "answer": answer_text,
        "tool_calls": tool_calls,
        "sources": [
            {
                "source": h.source,
                "name": h.name,
                "id": h.id,
                "score": h.score,
            }
            for h in hits
        ],
    }
