"""Load the saved FAISS index and return the top-k chunks for a query."""
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path("data/index")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Retriever:
    def __init__(self):
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.model = SentenceTransformer(MODEL_NAME)

    def search(self, query, k=5, doc_id=None):
        """Return up to k chunks, optionally restricted to one NDA (doc_id like 'nda013')."""
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        # Search the whole index, then filter. The index is small (417 vectors), so this is cheap.
        scores, idx = self.index.search(q, self.index.ntotal)
        results = []
        for s, i in zip(scores[0], idx[0]):
            if i == -1:
                continue
            chunk = self.chunks[i]
            if doc_id and not chunk["chunk_id"].startswith(doc_id + "-"):
                continue
            results.append({**chunk, "score": float(s)})
            if len(results) == k:
                break
        return results
