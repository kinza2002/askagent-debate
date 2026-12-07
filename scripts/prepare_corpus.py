"""
Convert ContractNLI NDAs into plain-text files plus a manifest.

Each NDA becomes data/corpus/<doc_id>.txt. manifest.json records the title,
source URL, and date for each file, which ingest.py reads later.

Run: python scripts/prepare_corpus.py --n 40
"""
import argparse
import json
from pathlib import Path
from urllib.parse import unquote



RAW = Path("data/raw/contract-nli")
OUT = Path("data/corpus")
SOURCE = "ContractNLI (Koreeda & Manning, 2021)"


def load_documents():
    """Collect NDAs from train, dev and test, de-duplicated by the dataset id."""
    docs = {}
    for split in ["train.json", "dev.json", "test.json"]:
        data = json.loads((RAW / split).read_text(encoding="utf-8"))
        for d in data["documents"]:
            docs.setdefault(d["id"], d)
    return list(docs.values())


def main(n):
    OUT.mkdir(parents=True, exist_ok=True)
    docs = load_documents()
    print(f"Found {len(docs)} unique NDAs. Using the first {n}.")

    manifest = []
    for i, d in enumerate(docs[:n]):
        doc_id = f"nda{i:03d}"
        path = OUT / f"{doc_id}.txt"
        path.write_text(d["text"], encoding="utf-8")
        manifest.append({
            "doc_id": doc_id,
            "dataset_id": d["id"],   # keep the original id so labels can be matched later
            "title": unquote(d["file_name"]),
            "source": SOURCE,
            "url": d.get("url", ""),
            # ContractNLI does not provide dates for its NDAs, so do not invent them.
            "date": "not stated",
            "path": path.name,
        })

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {len(manifest)} files and manifest.json to {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=40)
    main(p.parse_args().n)