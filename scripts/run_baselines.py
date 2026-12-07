"""
Run both baselines on data/test_claims_40.json and save the results.
Cached per claim, so a rate-limit error can be fixed by rerunning.
Run: python scripts/run_baselines.py [--fresh]
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluation.baselines import single_llm, standard_rag

DEFAULT_TEST_FILE = Path("data/test_claims_40.json")
CACHE_DIR = Path("results/cache_baselines")
OUT_CSV = Path("results/baseline_run.csv")


def key(claim, system):
    raw = f"{system}|{claim['doc_id']}|{claim['claim']}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def cached(claim, system, fn):
    path = CACHE_DIR / f"{system}_{key(claim, system)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = fn()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_single(claim_text: str) -> dict:
    out = single_llm(claim_text)
    return {"verdict": out.verdict, "reason": out.reason}


def run_rag(claim_text: str, doc_id: str) -> dict:
    out, faith_score = standard_rag(claim_text, doc_id)
    return {
        "verdict": out.verdict,
        "reason": out.reason,
        "citations": out.citations,
        "faithfulness_score": faith_score,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--fresh", action="store_true", help="Clear baseline cache before running")
    args = parser.parse_args()

    if args.fresh and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    claims = json.loads(args.dataset.read_text(encoding="utf-8"))
    rows, errors = [], 0

    for i, c in enumerate(claims, 1):
        try:
            llm = cached(c, "single_llm", lambda c=c: run_single(c["claim"]))
            rag = cached(c, "standard_rag", lambda c=c: run_rag(c["claim"], c["doc_id"]))
        except Exception as e:
            errors += 1
            print(f"[{i:2}] ERROR on {c['doc_id']}: {e}")
            continue
        rows.append({
            "doc_id": c["doc_id"],
            "claim": c["claim"],
            "gold_label": c["gold_label"],
            "single_llm": llm["verdict"],
            "standard_rag": rag["verdict"],
            "rag_faithfulness": rag.get("faithfulness_score"),
        })
        print(f"[{i:2}] gold={c['gold_label']:<33} llm={llm['verdict']:<33} rag={rag['verdict']:<33} {c['doc_id']}")

    if rows:
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"\nRan {len(rows)} claims, {errors} errors.")
    if rows:
        for system in ["single_llm", "standard_rag"]:
            correct = sum(r[system] == r["gold_label"] for r in rows)
            print(f"{system}: {correct}/{len(rows)} = {correct/len(rows):.1%}")


if __name__ == "__main__":
    main()
