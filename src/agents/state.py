"""
Shared data structures for the debate graph.

GraphState is the single dictionary that every node reads and writes.
Each node returns only the keys it changed, and LangGraph merges them in.

The Pydantic models are the output schemas for LLM calls. Using
with_structured_output(...) means the model's reply is parsed into these
types, so a malformed answer fails loudly instead of silently passing bad
data to the next node.
"""
from typing import Dict, List, Literal, TypedDict

from pydantic import BaseModel, Field

# The four allowed verdicts. Used in both the state and the judge's output.
Verdict = Literal[
    "Supported",
    "Refuted",
    "Partially Supported / Conditional",
    "Insufficient Information",
]


class GraphState(TypedDict, total=False):
    # total=False: nodes can return partial updates, so not every key exists
    # at every step. The entry point sets the initial values.
    claim: str
    sub_queries: List[str]
    retrieved_docs: List[dict]      # each: chunk_id, source_title, section, date, content, score
    max_similarity: float           # best retrieval score, used for the short-circuit
    debate_round: int               # 0 before round 1, increments in the judge
    pro_arguments: List[str]        # one entry per round
    con_arguments: List[str]        # one entry per round
    judge_critique: str
    faithfulness_scores: Dict[str, int]   # keys: pro_score, con_score
    final_verdict: Verdict
    final_synthesis: str
    citations_used: List[str]       # chunk_ids the final synthesis cites
    unresolved_contradictions: bool  # judge's loop decision, read by the router in graph.py
    doc_id: str                     # the single NDA the claim is about, e.g. 'nda013'
    unsupported_claims: List[str]

class SubQueries(BaseModel):
    """Output of the retriever's query decomposition step."""
    queries: List[str] = Field(
        min_length=2,
        max_length=3,
        description="Targeted search queries covering the main rule and possible exceptions",
    )


class DebateJudgement(BaseModel):
    """Output of the judge node."""
    pro_score: int = Field(ge=1, le=5, description="Faithfulness of the Pro argument, 1-5")
    con_score: int = Field(ge=1, le=5, description="Faithfulness of the Con argument, 1-5")
    unresolved_contradictions: bool = Field(
        description="True if the debate left a material disagreement that another round could settle"
    )
    critique: str = Field(description="Short critique of both sides, naming any unsupported claims")
    verdict: Verdict
    unsupported_claims: List[str] = Field(
        description="Specific statements in the PRO or CON arguments that no cited chunk contains, including words not found in any chunk. Do not list conclusions, agreements, or summaries. Empty list if none."
    )
    synthesis: str = Field(description="Neutral summary of the verdict, citing chunk ids in brackets")
    citations_used: List[str] = Field(description="chunk_ids the synthesis relies on")