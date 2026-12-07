"""
Run every claim in data/test_claims_40.json through the debate graph.

Each claim's result is cached in results/cache/, so if the run stops
(for example, a Groq quota error) you can rerun the script and it picks up
where it left off. Use --fresh to recompute all results.

Run: python scripts/run_test_set.py [--fresh]
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

# Make Unicode printing safe on the Windows console.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.agents.graph import graph

DEFAULT_TEST_FILE = Path("data/test_claims_40.json")
CACHE_DIR = Path("results/cache")
OUT_CSV = Path("results/test_run.csv")


def cache_path(claim):
    # A short fingerprint of the claim and document, used as the cache filename.
    key = hashlib.sha1(f"{claim['doc_id']}|{claim['claim']}".encode("utf-8")).hexdigest()[:12]
    return CACHE_DIR / f"{key}.json"


def run_one(claim):
    """Return the result for one claim, from cache if it exists, otherwise run the graph."""
    path = cache_path(claim)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    # doc_id scopes retrieval to this one NDA, as we set up earlier.
    state = graph.invoke({"claim": claim["claim"], "doc_id": claim["doc_id"]})
    scores = state.get("faithfulness_scores") or {}
    result = {
        "doc_id": claim["doc_id"],
        "claim": claim["claim"],
        "gold_label": claim["gold_label"],
        "system_verdict": state.get("final_verdict"),
        "pro_score": scores.get("pro_score"),
        "con_score": scores.get("con_score"),
        "rounds": state.get("debate_round"),
        "max_similarity": round(float(state.get("max_similarity", 0.0)), 4),
        "citations": state.get("citations_used", []),
        "unsupported_claims": state.get("unsupported_claims", []),
        "synthesis": state.get("final_synthesis", ""),
        "judge_critique": state.get("judge_critique", ""),
        "pro_arguments": state.get("pro_arguments", []),
        "con_arguments": state.get("con_arguments", []),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--fresh", action="store_true", help="Clear debate cache before running")
    args = parser.parse_args()

    if args.fresh and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    claims = json.loads(args.dataset.read_text(encoding="utf-8"))
    rows, errors = [], 0

    for i, claim in enumerate(claims, 1):
        try:
            r = run_one(claim)
        except Exception as e:
            # Record the failure and carry on, so one bad claim doesn't stop the run.
            errors += 1
            print(f"[{i:2}] ERROR on {claim['doc_id']}: {e}")
            continue
        rows.append(r)
        match = "MATCH" if r["system_verdict"] == r["gold_label"] else "miss "
        print(f"[{i:2}] {match} gold={r['gold_label']:<33} system={str(r['system_verdict']):<33} {r['doc_id']}")

    if rows:
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        skip_cols = {"citations", "unsupported_claims", "synthesis", "judge_critique", "pro_arguments", "con_arguments"}
        fieldnames = [k for k in rows[0] if k not in skip_cols]
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in writer.fieldnames})

    correct = sum(r["system_verdict"] == r["gold_label"] for r in rows)
    print(f"\nRan {len(rows)} claims, {errors} errors.")
    if rows:
        print(f"Verdict agreement with gold label: {correct}/{len(rows)} = {correct/len(rows):.1%}")
    print(f"Per-claim results are in {CACHE_DIR}/ and the summary table is in {OUT_CSV}.")


if __name__ == "__main__":
    main()
