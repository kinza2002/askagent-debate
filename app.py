"""
Streamlit UI for the Adversarial Multi-Agent Debate Claim Verification System.
Run: streamlit run app.py
"""
import json
from pathlib import Path

import streamlit as st

from src.agents.graph import graph

MANIFEST_PATH = Path("data/corpus/manifest.json")

st.set_page_config(page_title="Adversarial Debate Claim Verifier", layout="wide")
st.title("Adversarial Multi-Agent Debate for Policy & NDA Verification")
st.caption("Retriever -> Pro-Agent vs. Con-Agent -> Impartial Judge (LangGraph + Groq + FAISS)")

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
doc_options = {"All NDAs (corpus-wide)": None}
for item in manifest:
    doc_options[f"{item['doc_id']} — {item['title']}"] = item["doc_id"]

with st.sidebar:
    st.header("Query Settings")
    selected_label = st.selectbox("Target Document", list(doc_options.keys()), index=1)
    doc_id = doc_options[selected_label]
    example = st.selectbox(
        "Example Claims",
        [
            "Custom claim...",
            "Both the 1st Party and the 2nd Party are bound by the confidentiality obligations in Section V of the Agreement.",
            "The Receiving Party must use Confidential Information only for the stated purpose.",
            "The Receiving Party must pay the Disclosing Party a royalty on Confidential Information.",
            "Upon written request, the receiving Party must return all Proprietary Information without keeping any copies.",
        ],
    )

default_claim = "" if example == "Custom claim..." else example
claim = st.text_area("Enter a claim to verify:", value=default_claim, height=90)

if st.button("Run Adversarial Debate", type="primary", disabled=not claim.strip()):
    with st.spinner("Running Retriever, Pro/Con Debate, and Judge..."):
        state = graph.invoke({"claim": claim.strip(), "doc_id": doc_id})

    verdict = state.get("final_verdict", "Unknown")
    scores = state.get("faithfulness_scores") or {}
    rounds = state.get("debate_round", 0)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Final Verdict", verdict)
    col2.metric("Debate Rounds", rounds)
    col3.metric("PRO Faithfulness", f"{scores.get('pro_score', 0)}/5")
    col4.metric("CON Faithfulness", f"{scores.get('con_score', 0)}/5")

    st.subheader("Judge Synthesis")
    st.info(state.get("final_synthesis", ""))
    if state.get("judge_critique"):
        st.write("**Judge Critique:**", state["judge_critique"])
    if state.get("citations_used"):
        st.write("**Verified Citations:**", ", ".join(f"`{c}`" for c in state["citations_used"]))
    if state.get("unsupported_claims"):
        st.warning("Flagged Unsupported Statements: " + "; ".join(state["unsupported_claims"]))

    st.subheader("Debate Transcript")
    pro_args = state.get("pro_arguments", [])
    con_args = state.get("con_arguments", [])
    if not pro_args:
        st.write("Short-circuited before debate due to low retrieval similarity.")
    for r_idx in range(max(len(pro_args), len(con_args))):
        st.markdown(f"#### Round {r_idx + 1}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**PRO Agent (Affirmative)**")
            st.write(pro_args[r_idx] if r_idx < len(pro_args) else "_No argument_")
        with c2:
            st.markdown("**CON Agent (Adversarial Auditor)**")
            st.write(con_args[r_idx] if r_idx < len(con_args) else "_No argument_")

    with st.expander("Retrieved Evidence & Sub-Queries"):
        st.write("**Sub-queries:**", state.get("sub_queries", []))
        st.write(f"**Best similarity:** {state.get('max_similarity', 0.0):.3f}")
        for doc in state.get("retrieved_docs", []):
            st.markdown(f"**`[{doc['chunk_id']}]`** (score `{doc['score']:.3f}` — {doc['source_title']})")
            st.text(doc["content"])
