"""
Build dataset-derived test claims from ContractNLI expert annotations.

For each of the 40 corpus NDAs, every annotated hypothesis becomes a claim
with a gold label. We keep the dataset's exact hypothesis wording so the
gold label is never reworded by us.

Run: python scripts/build_dataset_claims.py
"""
import json
import random
from collections import Counter
from pathlib import Path

RAW = Path("data/raw/contract-nli")
MANIFEST = Path("data/corpus/manifest.json")
OUT = Path("data/test_claims_dataset.json")

# ContractNLI choice -> our verdict label
LABEL_MAP = {
    "Entailment": "Supported",
    "Contradiction": "Refuted",
    "NotMentioned": "Insufficient Information",
}

# Targets from the project spec. The 12 Nuanced claims are written by the group.
TARGETS = {"Supported": 10, "Refuted": 10, "Insufficient Information": 8}
SEED = 42


def load_all_documents():
    """Index every document across the three splits by its dataset id.
    Each entry keeps its split's labels, because hypothesis keys are split-specific."""
    docs = {}
    for split in ["train.json", "dev.json", "test.json"]:
        data = json.loads((RAW / split).read_text(encoding="utf-8"))
        for d in data["documents"]:
            docs.setdefault(str(d["id"]), (d, data["labels"]))
    return docs


def evidence_text(doc, span_ids):
    """Join the text of the annotated spans. Empty for NotMentioned."""
    parts = []
    for i in span_ids:
        start, end = doc["spans"][i]
        parts.append(doc["text"][start:end].strip())
    return " ".join(parts)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    docs = load_all_documents()

    rows = []
    missing = []
    for m in manifest:
        found = docs.get(str(m["dataset_id"]))
        if found is None:
            missing.append(m["doc_id"])
            continue
        doc, labels = found
        # Use the first annotator's set, and record that choice in the report.
        annotations = doc["annotation_sets"][0]["annotations"]
        for h, a in annotations.items():
            if a["choice"] not in LABEL_MAP:
                continue
            rows.append({
                "claim": labels[h]["hypothesis"],
                "gold_label": LABEL_MAP[a["choice"]],
                "doc_id": m["doc_id"],
                "dataset_hypothesis_id": h,
                "evidence": evidence_text(doc, a["spans"]),
                "source": "ContractNLI annotation_sets[0]",
            })

    if missing:
        print("WARNING: no dataset match for", missing)

    print(f"Candidate claims from {len(manifest) - len(missing)} NDAs: {len(rows)}")
    print("Candidates per label:", dict(Counter(r["gold_label"] for r in rows)))

    # Select a fixed-size, reproducible subset per label.
    # Supported and Refuted claims must have evidence text to be checkable.
    rng = random.Random(SEED)
    selected = []
    for label, n in TARGETS.items():
        pool = [r for r in rows if r["gold_label"] == label]
        if label != "Insufficient Information":
            pool = [r for r in pool if r["evidence"]]
        rng.shuffle(pool)
        take = pool[:n]
        if len(take) < n:
            print(f"SHORTFALL: {label} has only {len(take)} of {n} needed")
        selected += take

    OUT.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(selected)} claims to {OUT}")
    print("Selected per label:", dict(Counter(r["gold_label"] for r in selected)))


if __name__ == "__main__":
    main()