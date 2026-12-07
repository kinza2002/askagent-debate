"""
The four agent nodes of the debate graph.

Each node is a function that takes the current GraphState and returns a dict
containing only the keys it changed. LangGraph merges that dict into the state.

Flow:
    retriever_node  -> finds evidence; may short-circuit to END
    pro_agent_node  -> argues for the claim
    con_agent_node  -> argues against / qualifies the claim
    judge_agent_node -> scores both, picks a verdict, decides whether to loop

Graph.py (written next) wires these together and holds the loop logic.
"""
import json
import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.agents.openrouter_llm import OpenRouterChat
from src.agents.prompts import (
    DECOMPOSE_PROMPT,
    con_prompt,
    format_evidence,
    judge_prompt,
    pro_prompt,
)
from src.agents.state import DebateJudgement, GraphState, SubQueries
from src.rag.retrieve import Retriever

# Read .env from project root before any model object is created.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

# Model selection: use OpenRouter small/efficient Qwen models when OPENROUTER_API_KEY
# is configured (or Groq models when GROQ_API_KEY is configured).
if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("GROQ_API_KEY"):
    DEBATER_MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
    CON_MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
    JUDGE_MODEL = "qwen/qwen3-235b-a22b-2507"
    debater_llm = OpenRouterChat(model=DEBATER_MODEL, temperature=0, max_tokens=512)
    con_llm = OpenRouterChat(model=CON_MODEL, temperature=0, max_tokens=512)
    judge_llm = OpenRouterChat(model=JUDGE_MODEL, temperature=0, max_tokens=1100)
    judge_fallback_llm = debater_llm
else:
    DEBATER_MODEL = "qwen/qwen3.8-27b"
    CON_MODEL = "openai/gpt-oss-20b"
    JUDGE_MODEL = "openai/gpt-oss-120b"
    debater_llm = ChatGroq(model=DEBATER_MODEL, temperature=0, max_tokens=512)
    con_llm = ChatGroq(model=CON_MODEL, temperature=0, max_tokens=700, reasoning_effort="low")
    judge_llm = ChatGroq(model=JUDGE_MODEL, temperature=0, max_tokens=1100, reasoning_effort="low")
    if os.environ.get("OPENROUTER_API_KEY"):
        judge_fallback_llm = OpenRouterChat(
            model="qwen/qwen3-next-80b-a3b-instruct", temperature=0, max_tokens=1100
        )
    else:
        judge_fallback_llm = ChatGroq(model=DEBATER_MODEL, temperature=0, max_tokens=800)

TOP_K = 8                    # passages kept after merging sub-query results
PER_QUERY_K = 5              # passages retrieved per sub-query
SIMILARITY_THRESHOLD = 0.30  # below this, the corpus is judged not to cover the claim
MAX_ROUNDS = 2               # the debate stops after this many judge rounds


def invoke_json_model(llm, schema_cls, prompt: str, max_attempts: int = 3):
    """Call an LLM with JSON mode, falling back to plain-text JSON extraction if needed."""
    last_exc = None
    for attempt in range(max_attempts):
        try:
            return invoke_with_retry(
                llm.with_structured_output(schema_cls, method="json_mode"),
                prompt,
            )
        except Exception as exc:
            low = str(exc).lower()
            if not any(tok in low for tok in ("json_validate_failed", "tool_use_failed", "jsondecodeerror", "output_parsing_failure")):
                raise
            last_exc = exc
            try:
                raw = invoke_with_retry(llm, prompt + "\nOutput strictly valid single-line JSON, no extra text.").content
                m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                if m:
                    return schema_cls.model_validate(json.loads(m.group(0)))
            except Exception as inner_exc:
                last_exc = inner_exc
                if attempt < max_attempts - 1:
                    time.sleep(1.5)
    raise last_exc


def invoke_with_retry(runnable, prompt: str, max_attempts: int = 5):
    """Invoke a LangChain runnable with smart backoff on transient rate limits."""
    for attempt in range(max_attempts):
        try:
            return runnable.invoke(prompt)
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            is_tpd = "tokens per day" in low or "(tpd)" in low
            is_transient = any(
                tok in low for tok in ("429", "rate_limit", "rate limit", "timeout", "503", "502", "too many requests")
            )
            if attempt == max_attempts - 1 or not is_transient:
                raise
            m = re.search(r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)", low)
            if m:
                mins = float(m.group(1) or 0)
                val = float(m.group(2))
                secs = (val / 1000.0) if m.group(3) == "ms" else val
                parsed_wait = mins * 60.0 + secs + 1.5
                if is_tpd and parsed_wait > 120.0:
                    raise
                wait = min(parsed_wait, 125.0)
            else:
                if is_tpd:
                    raise
                wait = min(2 ** (attempt + 1), 30.0)
            print(f"  [retry] transient error ({type(exc).__name__}), sleeping {wait:.1f}s...", flush=True)
            time.sleep(wait)

# The retriever loads an embedding model (about 90 MB), so create it once and
# reuse it rather than loading it for every node call.
_retriever = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def _parse_subqueries(raw: str, fallback_claim: str) -> list[str]:
    """Parse 2-3 newline-separated search queries from plain LLM text."""
    queries = []
    for line in raw.splitlines():
        q = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"\'')
        if q:
            queries.append(q)
    return queries[:3] if queries else [fallback_claim]


def retriever_node(state: GraphState) -> dict:
    """Decompose the claim, search for each sub-query, merge, and check relevance."""
    claim = state["claim"]

    # Ask the LLM for 2-3 short search queries as plain text (avoids tool-call schema errors).
    raw_plan = invoke_with_retry(
        debater_llm,
        DECOMPOSE_PROMPT.format(claim=claim) + "\n\nOutput 2 or 3 queries, one per line, with no numbering or extra text.",
    ).content
    sub_queries = _parse_subqueries(raw_plan, claim)

    # Search both the original claim and the decomposed sub-queries so query
    # rewriting never drops direct lexical/semantic matches.
    best = {}
    for query in [claim] + sub_queries:
        for hit in get_retriever().search(query, k=PER_QUERY_K, doc_id=state.get("doc_id")):
            cid = hit["chunk_id"]
            if cid not in best or hit["score"] > best[cid]["score"]:
                best[cid] = hit

    # Sort by score and keep the top TOP_K passages overall.
    ranked = sorted(best.values(), key=lambda h: h["score"], reverse=True)[:TOP_K]
    max_similarity = ranked[0]["score"] if ranked else 0.0

    return {
        "sub_queries": sub_queries,
        "retrieved_docs": ranked,
        "max_similarity": max_similarity,
        # Start the debate with empty argument lists and round 0.
        "debate_round": 0,
        "pro_arguments": [],
        "con_arguments": [],
        "unresolved_contradictions": False,
    }
def short_circuit_node(state: GraphState) -> dict:
    """Used when retrieval finds nothing relevant. No debate takes place."""
    return {
        "final_verdict": "Insufficient Information",
        "final_synthesis": (
            "The corpus does not contain passages relevant to this claim "
            f"(best similarity {state['max_similarity']:.2f} is below the threshold)."
        ),
        "citations_used": [],
        "faithfulness_scores": {"pro_score": 0, "con_score": 0},
    }


def pro_agent_node(state: GraphState) -> dict:
    """Round N: argue for the claim. In round 2, rebut the CON agent's last argument."""
    # debate_round counts completed judge rounds, so the current round is one more.
    round_no = state["debate_round"] + 1
    evidence = format_evidence(state["retrieved_docs"])

    # Pass only the most recent CON argument. Earlier rounds are already
    # reflected in that argument, and passing the full history makes prompts longer.
    previous_con = state.get("con_arguments", [])[-1:]
    prompt = pro_prompt(state["claim"], evidence, round_no, previous_con)

    reply = invoke_with_retry(debater_llm, prompt).content.strip()
    if not reply:
        reply = invoke_with_retry(con_llm, prompt).content.strip()
    return {"pro_arguments": state.get("pro_arguments", []) + [reply]}


def con_agent_node(state: GraphState) -> dict:
    """Round N: audit for exceptions and contradictions. Runs after PRO in the same round."""
    round_no = state["debate_round"] + 1
    evidence = format_evidence(state["retrieved_docs"])

    # PRO has already spoken this round, so its latest argument is the last item.
    latest_pro = state.get("pro_arguments", [])[-1:]
    prompt = con_prompt(state["claim"], evidence, round_no, latest_pro)

    try:
        reply = invoke_with_retry(con_llm, prompt).content.strip()
    except Exception as exc:
        low = str(exc).lower()
        if "tokens per day" not in low and "(tpd)" not in low:
            raise
        reply = ""
    if not reply:
        reply = invoke_with_retry(debater_llm, prompt).content.strip()
    return {"con_arguments": state.get("con_arguments", []) + [reply]}


def judge_agent_node(state: GraphState) -> dict:
    """Score both sides, pick the verdict, and report whether to run another round."""
    evidence = format_evidence(state["retrieved_docs"])
    prompt = judge_prompt(
        state["claim"], evidence, state["pro_arguments"], state["con_arguments"]
    )

    # The judge's reply is parsed into DebateJudgement. If the primary judge
    # hits its daily token limit, fall back to judge_fallback_llm in JSON mode.
    try:
        judgement = invoke_with_retry(
            judge_llm.with_structured_output(DebateJudgement, method="json_schema"),
            prompt,
        )
    except Exception as exc:
        low = str(exc).lower()
        if "tokens per day" not in low and "(tpd)" not in low:
            raise
        print("  [fallback] Primary judge hit TPD; using fallback judge model...", flush=True)
        schema_hint = (
            "\n\nReturn ONLY valid JSON matching keys: "
            "pro_score (int 1-5), con_score (int 1-5), unresolved_contradictions (bool), "
            "critique (str), verdict ('Supported'|'Refuted'|'Partially Supported / Conditional'|'Insufficient Information'), "
            "unsupported_claims (list[str]), synthesis (str), citations_used (list[str])."
        )
        judgement = invoke_json_model(
            judge_fallback_llm,
            DebateJudgement,
            prompt + schema_hint,
        )
    # Only keep citations that refer to chunks the agents actually saw.
    # An id the model invented would otherwise look like evidence.
    retrieved_ids = {c["chunk_id"] for c in state["retrieved_docs"]}
    valid_citations = [cid for cid in judgement.citations_used if cid in retrieved_ids]

    return {
        "judge_critique": judgement.critique,
        "faithfulness_scores": {
            "pro_score": judgement.pro_score,
            "con_score": judgement.con_score,
        },
        "final_verdict": judgement.verdict,
        "final_synthesis": judgement.synthesis,
        "citations_used": valid_citations,
        "unsupported_claims": judgement.unsupported_claims,
        "unresolved_contradictions": judgement.unresolved_contradictions,
        "debate_round": state["debate_round"] + 1,
    }