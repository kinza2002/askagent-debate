"""
Check that the right NDA chunks come back for five test queries.
Run: python scripts/check_retrieval.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.rag.retrieve import Retriever

# Fill `expect` with a substring of the source title of the NDA you expect.
TESTS = [
    ("Recipient may share confidential information with its affiliates and employees", "IPTK"),    
    ("term of the agreement and how long confidentiality lasts", "EUNCL"),
    ("return or destruction of confidential information after termination", "EUNCL"),
    ("disclose the confidential information to the extent required by law", "Annex E"),
    ("governing law and jurisdiction of disputes", "Example-Mutual"),
]

r = Retriever()
hits = 0
for query, expect in TESTS:
    results = r.search(query, k=5)
    titles = [x["source_title"] for x in results]
    found = any(expect.lower() in t.lower() for t in titles)
    hits += found
    print(f"\nQ: {query}")
    for x in results[:3]:
        print(f"  {x['score']:.3f}  {x['source_title']}  [{x['chunk_id']}]")
    print("  ->", "PASS" if found else "FAIL", f"(expected '{expect}')")

print(f"\n{hits}/{len(TESTS)} queries retrieved the expected NDA in the top 5.")
