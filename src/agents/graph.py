"""
Wires the agent nodes into a LangGraph state machine.

Graph shape:

    retriever
       |-- max_similarity < threshold --> short_circuit --> END
       |-- otherwise -----------------> pro_agent --> con_agent --> judge
                                                                     |-- unresolved and round < MAX_ROUNDS --> pro_agent (next round)
                                                                     |-- otherwise ----------------------------> END

The routing functions only read the state and return a node name. They never
change the state, so the decisions are easy to test and explain.
"""
from pathlib import Path

from langgraph.graph import END, StateGraph

from src.agents.nodes import (
    MAX_ROUNDS,
    SIMILARITY_THRESHOLD,
    con_agent_node,
    judge_agent_node,
    pro_agent_node,
    retriever_node,
    short_circuit_node,
)
from src.agents.state import GraphState


def route_after_retrieval(state: GraphState) -> str:
    """Skip the debate entirely when no passage is similar enough to the claim."""
    if state["max_similarity"] < SIMILARITY_THRESHOLD:
        return "short_circuit"
    return "pro_agent"


def route_after_judge(state: GraphState) -> str:
    """Run another round only if the judge found an unresolved disagreement and rounds remain."""
    if state["unresolved_contradictions"] and state["debate_round"] < MAX_ROUNDS:
        return "pro_agent"
    return END


def build_graph():
    builder = StateGraph(GraphState)

    # Nodes: the names are used in the edges below.
    builder.add_node("retriever", retriever_node)
    builder.add_node("short_circuit", short_circuit_node)
    builder.add_node("pro_agent", pro_agent_node)
    builder.add_node("con_agent", con_agent_node)
    builder.add_node("judge", judge_agent_node)

    builder.set_entry_point("retriever")

    builder.add_conditional_edges(
        "retriever",
        route_after_retrieval,
        {"short_circuit": "short_circuit", "pro_agent": "pro_agent"},
    )
    builder.add_edge("short_circuit", END)

    # Within a round, Pro always runs before Con, and Con before the Judge.
    builder.add_edge("pro_agent", "con_agent")
    builder.add_edge("con_agent", "judge")

    builder.add_conditional_edges(
        "judge",
        route_after_judge,
        {"pro_agent": "pro_agent", END: END},
    )

    return builder.compile()


graph = build_graph()


def export_graph_png(path: str = "architecture_graph.png") -> None:
    """Save the graph diagram for the report. Falls back to Mermaid text if rendering fails."""
    try:
        Path(path).write_bytes(graph.get_graph().draw_mermaid_png())
        print(f"Saved {path}")
    except Exception as e:
        # draw_mermaid_png calls an external renderer, which may be unavailable offline.
        mmd = graph.get_graph().draw_mermaid()
        Path("architecture_graph.mmd").write_text(mmd, encoding="utf-8")
        print(f"PNG export failed ({e}). Saved Mermaid source to architecture_graph.mmd")


if __name__ == "__main__":
    export_graph_png()