"""
Merge the 28 audited ContractNLI claims (data/test_claims_dataset.json) with
the 12 group-authored Nuanced/Conditional claims (data/nuanced_claims.json)
into the full 40-claim benchmark at data/test_claims_40.json.

Run: python scripts/build_full_benchmark.py
"""
import json
from collections import Counter
from pathlib import Path

DATASET_CLAIMS = Path("data/test_claims_dataset.json")
NUANCED_CLAIMS = Path("data/nuanced_claims.json")
OUT_FILE = Path("data/test_claims_40.json")

EXPECTED_COUNTS = Counter({
    "Supported": 10,
    "Refuted": 10,
    "Partially Supported / Conditional": 12,
    "Insufficient Information": 8,
})


def main():
    base = json.loads(DATASET_CLAIMS.read_text(encoding="utf-8"))
    nuanced = json.loads(NUANCED_CLAIMS.read_text(encoding="utf-8"))
    combined = base + nuanced

    counts = Counter(c["gold_label"] for c in combined)
    assert counts == EXPECTED_COUNTS, f"Unexpected counts: {dict(counts)}"

    OUT_FILE.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(combined)} claims to {OUT_FILE}")
    print("Distribution:", dict(counts))


if __name__ == "__main__":
    main()
