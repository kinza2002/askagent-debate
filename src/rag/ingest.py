"""
Chunk the corpus, embed each chunk with all-MiniLM-L6-v2, and save a FAISS index.

Chunks are measured in tokens of the embedding model's own tokenizer, so a
chunk's length matches what the model actually sees.

Run: python -m src.rag.ingest
"""
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS_DIR = Path("data/corpus")
INDEX_DIR = Path("data/index")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 250      # below the model's 256-token limit
OVERLAP_TOKENS = 50


def chunk_text(model, text):
    """Split text into overlapping windows of CHUNK_TOKENS tokens."""
    tokenizer = model.tokenizer
    ids = tokenizer.encode(text, add_special_tokens=False)
    step = CHUNK_TOKENS - OVERLAP_TOKENS
    chunks = []
    for start in range(0, len(ids), step):
        window = ids[start:start + CHUNK_TOKENS]
        chunks.append(tokenizer.decode(window))
        if start + CHUNK_TOKENS >= len(ids):
            break
    return chunks


def build_index():
    manifest = json.loads((CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(MODEL_NAME)

    records = []
    for doc in manifest:
        text = (CORPUS_DIR / doc["path"]).read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_text(model, text)):
            records.append({
                "chunk_id": f"{doc['doc_id']}-c{i:03d}",
                "source_title": doc["title"],
                "section": f"chunk {i + 1}",   # NDAs have no reliable section headers
                "date": doc["date"],
                "content": chunk,
            })

    print(f"{len(manifest)} documents -> {len(records)} chunks")

    # normalize_embeddings=True makes inner product equal cosine similarity.
    embeddings = model.encode(
        [r["content"] for r in records],
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved index with {index.ntotal} vectors to {INDEX_DIR}")


if __name__ == "__main__":
    build_index()