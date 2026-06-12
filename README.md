# ygo-rag

> A RAG system for Yu-Gi-Oh! domain knowledge — card definitions, rules, deck notes, replays and agent trajectories unified into a queryable knowledge base, exposed through a FastAPI `/chat` endpoint backed by Claude.

The knowledge layer underneath the [yugioh-kt-copilot](https://github.com/RemarkWang/yugioh-kt-copilot) decision engine — instead of stuffing all rules and card effects into a Copilot prompt, this service lets the agent retrieve only what's relevant at the moment of decision.

## What it does

Ingests **five categories of knowledge** into a single SQLite store, then serves answers via Claude with a tool-augmented retrieval loop:

| Source | What goes in | Why |
|---|---|---|
| **Cards** | ~14,000 entries from YGOPro's `cards.cdb` (FTS5 + embeddings) | Card-effect lookups are the most frequent query |
| **Rules** | The official YGO rulebook (PDF) + curated rule notes | Spell-speed / chain ordering / priority questions |
| **Deck notes** | KT-specific decklists, knowledge book, design rationale | Decoded "why does this combo exist" knowledge |
| **Replays** | Action-flow logs from `yrp_replay_log.py` | "What happened in match X" Q&A |
| **Agent trajectories** | First-turn opening cases from KT Copilot | Few-shot priors for the Copilot itself |

Hybrid retrieval: **FTS5 keyword search** (with `jieba` for CJK tokenization) **+ vector search** (`sqlite-vec` over OpenAI `text-embedding-3-large`).

## Architecture

```
                    ┌─────────────────────────┐
                    │  FastAPI /chat          │
                    │  Claude Sonnet 4.6      │
                    └───────┬─────────────────┘
                            │ tool_use loop
                            ▼
   ┌────────────────────────┴────────────────────────┐
   │  Retrieval tools                                │
   │  - search_cards(query, k)                       │
   │  - search_rules(query, k)                       │
   │  - search_kt_trajectories(hand_profile)         │
   │  - lookup_card_by_id(id)                        │
   │  - get_deck_stats(deck_name)                    │
   │  - run_kt_simulation(hand)  ← calls KT Copilot  │
   └────────────────────────┬────────────────────────┘
                            │
                            ▼
              ┌─────────────┴───────────────┐
              │  store/ygo.db (single file) │
              │  - cards (FTS5 + vec)       │
              │  - rules (FTS5 + vec)       │
              │  - notes (FTS5 + vec)       │
              │  - kt_trajectories          │
              │  - kt_search_priors         │
              └─────────────────────────────┘
```

## Repository layout

```
ygo-rag/
├── server/                FastAPI service + Claude tool loop
│   ├── main.py            /chat endpoint
│   ├── claude_client.py   Anthropic SDK wrapper with tool_use handling
│   ├── retrieval.py       Hybrid FTS5 + vector retrieval
│   ├── kt_tools.py        KT-specific tools (trajectory lookup, sim run)
│   ├── env_tools.py       OCGCore env tools
│   ├── sl_tools.py        SL policy inspection tools
│   └── stats_tools.py     Deck stat lookups
│
├── ingest/                Pipeline that builds store/ygo.db
│   ├── 01_export_cards.py        cards.cdb → corpus + FTS5 table
│   ├── 02_embed_rulebook.py      Rulebook PDF → chunks → embeddings
│   ├── 03_embed_cards.py         Card text → embeddings
│   ├── 04_embed_notes.py         Personal notes + KT docs → embeddings
│   ├── 05_embed_kt_trajectories.py
│   ├── 06_embed_kb_modules.py
│   ├── 07_build_kt_search_priors.py
│   ├── 08_auto_label_card_roles.py
│   ├── 09_label_deck.py
│   └── 10_label_external_cards.py
│
├── roles/                 LLM role prompts + few-shot examples
│   ├── universal_card_roles.md
│   └── few_shot_examples.md
│
├── requirements.txt       FastAPI, anthropic, openai, sqlite-vec, jieba, pypdf
├── .env.example
└── (.env, store/, corpus/ are gitignored)
```

## Quick start

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env
# Edit .env and add:
#   ANTHROPIC_API_KEY=sk-ant-...
#   OPENAI_API_KEY=sk-...

# 3. Build the knowledge store (Phase 1: just cards)
python ingest/01_export_cards.py

# 4. (Optional) Build later phases
python ingest/02_embed_rulebook.py     # PDF chunking + embeddings
python ingest/03_embed_cards.py        # Card embeddings (cost: ~$3 for 14k cards)
python ingest/04_embed_notes.py        # Personal notes + KT docs

# 5. Start the server
uvicorn server.main:app --reload --port 8000

# 6. Test
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "灰流丽 vs 幽鬼兔 在什么情况下选哪个?"}'
```

## What's interesting in the code

- **Hybrid retrieval, not pure vector.** FTS5 still beats vector search on exact card-name lookups; vector search wins on "find me cards that do X-like things." The retrieval layer runs both and reranks.
- **CJK-aware FTS.** `jieba` tokenizes Chinese before insertion into FTS5, which would otherwise treat each character as its own token (terrible recall for multi-character card names).
- **Tool-augmented Claude loop.** The chat endpoint exposes ~6 tools to the model; Claude decides which to call. No fixed RAG pipeline — the model can do `lookup_card_by_id → search_rules → search_kt_trajectories` adaptively.
- **Pluggable KT integration.** The `kt_tools` module bridges to the [yugioh-kt-copilot](https://github.com/RemarkWang/yugioh-kt-copilot) engine, so "what should I play with this hand" becomes a live tool call instead of a static lookup.
- **Single-file SQLite store.** Everything (cards, rules, notes, embeddings, FTS indexes) lives in `store/ygo.db`. Easy to back up, easy to ship to another machine, easy to inspect with the `sqlite3` CLI.

## Dependencies

Code-only repo. To run end-to-end you also need:

| Dependency | Source |
|---|---|
| `cards.cdb` | Shipped with [YGOPro / MyCard](https://github.com/mycard) |
| YGO rulebook PDF | Public rulebook (Konami / OCG) |
| KT knowledge base | [yugioh-kt-copilot](https://github.com/RemarkWang/yugioh-kt-copilot) repo + its private corpus |
| `OPENAI_API_KEY` | For embeddings (`text-embedding-3-large`) |
| `ANTHROPIC_API_KEY` | For Claude Sonnet 4.6 at the chat layer |

Several ingest scripts hard-code paths to my local layout (`/Users/remark/Documents/游戏王/KT/...`). Adjust the path constants near the top of each script for your environment.

## Status

Phase 1 (MVP): ✅ cards.cdb full ingestion + FTS5 + FastAPI `/chat` + Claude Sonnet answers
Phase 2: 🔄 Vector embeddings + hybrid retrieval reranker
Phase 3: 🔄 KT trajectory + agent-tool integration
Phase 4: 🔲 Web UI

## Security notes

- `.env` is gitignored. **Never commit real API keys.**
- The repo's `.env.example` ships only placeholder values.
- If you ever expose your local `.env`, **revoke both keys immediately** at:
  - https://console.anthropic.com/settings/keys
  - https://platform.openai.com/api-keys

## Related repositories

- [RemarkWang/yugioh-kt-copilot](https://github.com/RemarkWang/yugioh-kt-copilot) — Decision engine that consumes this RAG service
- [RemarkWang/ygo-feishu-sync](https://github.com/RemarkWang/ygo-feishu-sync) — Where the match records come from
- [RemarkWang/yrp-parser](https://github.com/RemarkWang/yrp-parser) — Replay parsing under everything

## License

[MIT](LICENSE) — Tairan Wang, 2026.
