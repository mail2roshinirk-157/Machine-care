"""Run the 20-question RAG evaluation against a LIVE Neon + Gemini setup.

Usage:
    python -m src.rag.eval_rag --questions tests/rag_eval_20.json

Note: Requires DATABASE_URL (with ingested chunks) and GEMINI_API_KEY in env.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.api.config import get_settings
from src.api.db import Database
from src.rag.gemini_client import GeminiClient
from src.rag.retriever import answer_question


def run_eval(questions_path: Path, delay_sec: float = 1.5, out_path: Path | None = None) -> dict:
    settings = get_settings()
    db = Database(settings)
    gemini = GeminiClient(settings)
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    results = []
    passed = 0
    for item in questions:
        res = answer_question(item["question"], db, gemini, settings)
        ans_lower = res["answer"].lower()
        found_ok = bool(res["found"]) == bool(item["expect_found"])
        terms_ok = all(t.lower() in ans_lower for t in item["expected_terms"])
        source_ok = True
        if item.get("expected_source"):
            source_ok = any(
                s["source_file"] == item["expected_source"] for s in res["sources"]
            )
        ok = found_ok and terms_ok and source_ok
        if ok:
            passed += 1
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "passed": ok,
                "expect_found": item["expect_found"],
                "actual_found": res["found"],
                "source_ok": source_ok,
                "terms_ok": terms_ok,
                "answer_preview": res["answer"][:200],
            }
        )
        print(
            f"[Q{item['id']:02d} {item['category']:<12}] {'PASS' if ok else 'FAIL'} "
            f"(found={res['found']}, expected={item['expect_found']})"
        )
        if delay_sec > 0:
            time.sleep(delay_sec)

    summary = {
        "total": len(questions),
        "passed": passed,
        "failed": len(questions) - passed,
        "accuracy": round(passed / len(questions), 4) if questions else 0.0,
        "results": results,
    }
    if out_path:
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nLive RAG 20-Q Evaluation: {passed}/{len(questions)} passed ({summary['accuracy']*100:.1f}%)")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=Path("tests/rag_eval_20.json"))
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds between Gemini calls")
    parser.add_argument("--out", type=Path, default=Path("tests/rag_eval_results.json"))
    args = parser.parse_args()
    run_eval(args.questions, delay_sec=args.delay, out_path=args.out)
