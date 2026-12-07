"""
Run one claim through the full debate graph and print the result.
Run: python scripts/run_claim.py "your claim here" nda013
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.agents.graph import graph

claim = sys.argv[1] if len(sys.argv) > 1 else (
    "The Receiving Party may share confidential information with its affiliates."
)
doc_id = sys.argv[2] if len(sys.argv) > 2 else "nda013"

state = graph.invoke({"claim": claim, "doc_id": doc_id})

print("\nVERDICT:", state["final_verdict"])
print("Faithfulness:", state.get("faithfulness_scores"))
print("Debate rounds:", state.get("debate_round"))
print("Citations:", state.get("citations_used"))
print("Unsupported claims:", state.get("unsupported_claims"))
print("\nSYNTHESIS:\n", state.get("final_synthesis"))