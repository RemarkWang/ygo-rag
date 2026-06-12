"""
用 KT few-shot 给任意卡组打 role 标签。
验证 schema 跨卡组泛化。

用法:
    python ingest/09_label_deck.py 混沌
"""
from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / os.environ.get("YGO_RAG_DB", "store/ygo.db")
KT_ENV_DIR = Path("/Users/remark/Documents/游戏王/KT/环境")

# 复用 08 的 label_card 等
sys.path.insert(0, str(ROOT / "ingest"))
spec = importlib.util.spec_from_file_location(
    "labeler", ROOT / "ingest" / "08_auto_label_card_roles.py"
)
labeler = importlib.util.module_from_spec(spec)
sys.modules["labeler"] = labeler
spec.loader.exec_module(labeler)


def main() -> None:
    deck_name = sys.argv[1] if len(sys.argv) > 1 else "混沌"
    archetype = sys.argv[2] if len(sys.argv) > 2 else deck_name

    sys.path.insert(0, str(KT_ENV_DIR))
    from kt_ocgcore_env.ydk_loader import load_ydk, resolve_ydk
    deck = load_ydk(resolve_ydk(deck_name))

    print(f"Deck: {deck_name}  main={len(deck.main)} extra={len(deck.extra)}")

    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row

    # 取 unique cards (main + extra)
    all_ids = list(Counter(deck.main).keys()) + list(Counter(deck.extra).keys())
    cards = []
    for cid in all_ids:
        row = con.execute(
            "SELECT id, name, tags, desc FROM cards WHERE id = ?", (cid,)
        ).fetchone()
        if row:
            cards.append(dict(row))
        else:
            # alias 备用
            for d in (-1, 1):
                r2 = con.execute(
                    "SELECT id, name, tags, desc FROM cards WHERE id = ?", (cid + d,)
                ).fetchone()
                if r2:
                    c = dict(r2)
                    c["id"] = cid
                    cards.append(c)
                    break
    con.close()

    print(f"  从 ygo.db 查到 {len(cards)} 张 unique cards")
    print(f"  使用 KT few-shot 示例做泛化标注 (Sonnet 4.6)")
    print()

    results = []
    t0 = time.time()
    for i, c in enumerate(cards, 1):
        labeled = labeler.label_card(c, archetype=archetype)
        labeled["id"] = c["id"]
        labeled["name"] = c["name"]
        results.append(labeled)
        u = labeled.get("universal_roles", [])
        a = labeled.get("archetype_roles", [])
        ss = labeled.get("starter_score", "—")
        print(f"  {i:>2}/{len(cards)}  {c['name'][:18]:<18s}  universal={u}  archetype={a}  score={ss}  ({time.time()-t0:.1f}s)")

    out = ROOT / "store" / f"auto_labeled_{deck_name}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten {out}")

    # 一份精简 markdown 报告
    md_lines = [f"# {deck_name} 自动标注结果\n",
                f"用 KT few-shot 示例做的零样本（zero-shot for {deck_name}）泛化标注。",
                f"使用 Schema：universal_card_roles.md\n", ""]
    for r in results:
        u = ", ".join(r.get("universal_roles", []))
        a = ", ".join(r.get("archetype_roles", []))
        ss = r.get("starter_score", "—")
        notes = r.get("notes", "")
        md_lines.append(f"## {r['name']}（{r['id']}）")
        md_lines.append(f"- **universal_roles**: {u or '(空)'}")
        md_lines.append(f"- **archetype_roles**: {a or '(空)'}")
        md_lines.append(f"- **starter_score**: {ss}")
        md_lines.append(f"- **notes**: {notes}")
        md_lines.append("")
    md_out = ROOT / "store" / f"auto_labeled_{deck_name}.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Report  {md_out}")


if __name__ == "__main__":
    main()
