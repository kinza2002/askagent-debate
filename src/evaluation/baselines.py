"""
Two baselines to compare against the debate system.

single_llm:   the model judges the claim with no documents at all.
standard_rag: the model gets the top 5 chunks from the same NDA, one time,
              and gives one verdict. No debate, no judge.

Both use the same debater model and the same NDA scope as the debate system,
so the only difference is the architecture.
"""
import os
from pathlib import Path
from typing import Any, List, Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, field_validator

from src.agents.nodes import (
    debater_llm,
    get_retriever,
    invoke_json_model,
    invoke_with_retry,
    judge_fallback_llm,
    judge_llm,
)
from src.agents.openrouter_llm import OpenRouterChat
from src.agents.prompts import format_evidence

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

if os.environ.get("GROQ_API_KEY"):
    _debater_alt_llm = ChatGroq(
        model="openai/gpt-oss-20b", temperature=0, max_tokens=500, reasoning_effort="low"
    )
    _debater_safe_llm = ChatGroq(
        model="openai/gpt-oss-safeguard-20b", temperature=0, max_tokens=250, reasoning_effort="low"
    )
    _debater_last_llm = ChatGroq(model="allam-2-7b", temperature=0, max_tokens=400)
    _DEBATER_CHAIN = [
        (debater_llm, False),
        (_debater_alt_llm, False),
        (_debater_safe_llm, False),
        (_debater_last_llm, False),
    ]
    _JUDGE_CHAIN = [(judge_llm, True), (judge_fallback_llm, False), (_debater_last_llm, False)]
else:
    _or_small = OpenRouterChat("qwen/qwen3-30b-a3b-instruct-2507", temperature=0, max_tokens=450)
    _DEBATER_CHAIN = [(debater_llm, False), (_or_small, False)]
    _JUDGE_CHAIN = [(judge_llm, False), (_or_small, False)]


def _call_with_fallbacks(schema_cls, prompt: str, models: list):
    """Try models in order, falling back on daily TPD exhaustion or 413 payload limit."""
    last_exc = None
    for idx, (llm, use_json_schema) in enumerate(models):
        try:
            if use_json_schema:
                return invoke_with_retry(
                    llm.with_structured_output(schema_cls, method="json_schema"),
                    prompt,
                )
            return invoke_json_model(llm, schema_cls, prompt)
        except Exception as exc:
            low = str(exc).lower()
            should_fallback = (
                "tokens per day" in low
                or "(tpd)" in low
                or "413" in low
                or "request too large" in low
                or "json_validate_failed" in low
                or "output_parsing_failure" in low
            )
            if not should_fallback or idx == len(models) - 1:
                raise
            last_exc = exc
    raise last_exc if last_exc is not None else RuntimeError("No fallback models configured")


Verdict = Literal[
    "Supported",
    "Refuted",
    "Partially Supported / Conditional",
    "Insufficient Information",
]


class BaselineVerdict(BaseModel):
    verdict: Verdict
    reason: str = Field(description="One sentence explaining the verdict")
    citations: List[str] = Field(
        default_factory=list,
        description="chunk_ids from the evidence supporting the reason (empty if none)",
    )

    @field_validator("verdict", mode="before")
    @classmethod
    def _normalize_verdict(cls, v: Any) -> str:
        s = str(v).strip()
        low = s.lower()
        if "partially" in low or "conditional" in low:
            return "Partially Supported / Conditional"
        if "insufficient" in low or "not mentioned" in low:
            return "Insufficient Information"
        if "refuted" in low or "contradict" in low:
            return "Refuted"
        if "supported" in low or "entail" in low:
            return "Supported"
        return s

    @field_validator("citations", mode="before")
    @classmethod
    def _normalize_citations(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return [str(x).strip() for x in v]
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return []


class FaithfulnessRating(BaseModel):
    score: int = Field(ge=1, le=5, description="Citation faithfulness 1-5")
    notes: str = Field(description="One sentence justification of the score")

    @field_validator("notes", mode="before")
    @classmethod
    def _normalize_notes(cls, v: Any) -> str:
        if isinstance(v, list):
            return " ".join(str(x) for x in v)
        return str(v)


RULES = """Choose exactly one verdict:
- Supported: the text states the claim (or permits it when phrased with 'some' / 'in some circumstances').
- Refuted: the text directly contradicts or prohibits the claim.
- Partially Supported / Conditional: an unqualified claim holds only under conditions, exceptions, or time limits stated in the text.
- Insufficient Information: the text does not address the claim.
Return the verdict, one sentence of reason, and cited chunk_ids (empty list if none)."""


def single_llm(claim: str) -> BaselineVerdict:
    """No documents. The model answers from its own knowledge."""
    prompt = (
        "Judge whether this claim about a non-disclosure agreement is true.\n\n"
        f"Claim: {claim}\n\n"
        "You have no documents. Answer from general knowledge of NDAs.\n\n" + RULES
    )
    return _call_with_fallbacks(
        BaselineVerdict,
        prompt + "\n\nRespond ONLY in JSON with keys: verdict, reason, citations.",
        _DEBATER_CHAIN,
    )


def standard_rag(claim: str, doc_id: str) -> tuple[BaselineVerdict, int]:
    """Retrieve once from the claim's NDA, answer in one pass, and score faithfulness."""
    chunks = get_retriever().search(claim, k=5, doc_id=doc_id)
    evidence = format_evidence(chunks)
    prompt = (
        "Judge whether this claim is supported by the evidence below.\n\n"
        f"Claim: {claim}\n\nEvidence:\n{evidence}\n\n"
        "Use only the evidence and cite chunk_ids you rely on.\n\n" + RULES
    )
    out = _call_with_fallbacks(
        BaselineVerdict,
        prompt + "\n\nRespond ONLY in JSON with keys: verdict, reason, citations.",
        _DEBATER_CHAIN,
    )
    valid_ids = {c["chunk_id"] for c in chunks}
    out.citations = [cid.strip("[]") for cid in out.citations if cid.strip("[]") in valid_ids]

    # LLM-as-a-Judge faithfulness check on the Standard RAG output for fair comparison
    j_prompt = (
        "Score the faithfulness (1-5) of this Standard RAG answer against the retrieved evidence.\n"
        "5 = every cited statement is directly entailed by the cited chunks (or properly refuses when absent).\n"
        "1 = unsupported claims, wrong/missing citations, or hallucinated facts.\n\n"
        f"Claim: {claim}\nVerdict: {out.verdict}\nReason: {out.reason}\nCitations: {out.citations}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Respond ONLY in JSON with keys: score (int 1-5), notes (str)."
    )
    rating = _call_with_fallbacks(
        FaithfulnessRating,
        j_prompt,
        _JUDGE_CHAIN,
    )
    return out, rating.score