"""
Apply the checked annotation decisions to the test set and print the final counts.
Run: python scripts/finalize_test_set.py
"""
import json
from collections import Counter
from pathlib import Path

PATH = Path("data/test_claims_dataset.json")
claims = json.loads(PATH.read_text(encoding="utf-8"))

# 1. Remove the two claims that the NDA text does not support.
DROP = {
    ("nda006", "Receiving Party may create a copy of some Confidential Information in some circumstances."),
    ("nda019", "Receiving Party shall not disclose the fact that Agreement was agreed or negotiated."),
}
claims = [c for c in claims if (c["doc_id"], c["claim"]) not in DROP]

# 2. Correct one label: the NDA defines CI as all information, so "technical only" is contradicted.
for c in claims:
    if c["doc_id"] == "nda033" and c["claim"] == "Confidential Information shall only include technical information.":
        c["gold_label"] = "Refuted"

# 3. Add the two replacements, checked by hand against the NDA text.
ADD = [
    {
        "claim": "Some obligations of Agreement may survive termination of Agreement.",
        "gold_label": "Supported",
        "doc_id": "nda024",
        "dataset_hypothesis_id": None,
        "evidence": "The Recipient’s obligations of confidentiality and nondisclosure shall survive termination of PHCS’ business dealings with the Recipient.",
        "source": "manual replacement, checked against corpus text",
    },
    {
        "claim": "Receiving Party shall not disclose the fact that Agreement was agreed or negotiated.",
        "gold_label": "Insufficient Information",
        "doc_id": "nda001",
        "dataset_hypothesis_id": None,
        "evidence": "",
        "source": "manual replacement, checked against corpus text (no matches for existence/negotiat)",
    },
]
existing = {(c["doc_id"], c["claim"]) for c in claims}
for row in ADD:
    if (row["doc_id"], row["claim"]) not in existing:
        claims.append(row)

PATH.write_text(json.dumps(claims, indent=2, ensure_ascii=False), encoding="utf-8")

counts = Counter(c["gold_label"] for c in claims)
print("Total:", len(claims))
print("Per label:", dict(counts))
assert counts == Counter({"Supported": 10, "Refuted": 10, "Insufficient Information": 8}), "Counts are off"
print("Counts match the target: 10 Supported, 10 Refuted, 8 Insufficient Information.")