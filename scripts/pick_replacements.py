"""
Show unused candidate claims so you can pick two replacements.
Run: python scripts/pick_replacements.py
"""
import json
import random
from pathlib import Path

RAW = Path("data/raw/contract-nli")
MANIFEST = Path("data/corpus/manifest.json")
TEST_FILE = Path("data/test_claims_dataset.json")
LABEL_MAP = {"Entailment": "Supported", "Contradiction": "Refuted", "NotMentioned": "Insufficient Information"}


def load_all_documents():
    docs = {}
    for split in ["train.json", "dev.json", "test.json"]:
        data = json.loads((RAW / split).read_text(encoding="utf-8"))
        for d in data["documents"]:
            docs.setdefault(str(d["id"]), (d, data["labels"]))
    return docs


def evidence_text(doc, span_ids):
    return " ".join(doc["text"][doc["spans"][i][0]:doc["spans"][i][1]].strip() for i in span_ids)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    docs = load_all_documents()
    used = {(x["doc_id"], x["claim"]) for x in json.loads(TEST_FILE.read_text(encoding="utf-8"))}

    rows = []
    for m in manifest:
        doc, labels = docs[str(m["dataset_id"])]
        for h, a in doc["annotation_sets"][0]["annotations"].items():
            if a["choice"] not in LABEL_MAP:
                continue
            claim = labels[h]["hypothesis"]
            if (m["doc_id"], claim) in used:
                continue
            rows.append({
                "doc_id": m["doc_id"],
                "claim": claim,
                "gold_label": LABEL_MAP[a["choice"]],
                "evidence": evidence_text(doc, a["spans"]),
            })

    random.seed(3)
    for label in ["Supported", "Insufficient Information"]:
        pool = [r for r in rows if r["gold_label"] == label and (label != "Supported" or r["evidence"])]
        print(f"\n=== {label}: pick ONE of these ===")
        for r in random.sample(pool, 5):
            print(f"\n{r['doc_id']} | {r['claim']}\nEVIDENCE: {r['evidence'][:400] or '(none)'}")


if __name__ == "__main__":
    main()