"""
F9 — Supervisor graph (wiring).

Connects: recall memory -> supervisor -> specialist agent -> back to
supervisor -> ... -> generate -> critic -> finish (remember + END) or
revise (back to supervisor).

A revisions cap (state["max_revisions"]) plus LangGraph's own
recursion_limit guarantee the graph always terminates, even if the
supervisor keeps mis-routing.
"""
from langgraph.graph import StateGraph, END

from app.state import AgentState
from app.agents.retriever import retriever_agent
from app.agents.web import web_agent
from app.agents.data_sql import data_agent
from app.agents.code_agent import code_agent
from app.agents.supervisor import supervisor
from app.agents.generate import generate_agent
from app.agents.critic import critic
from app.memory import recall, remember
from app.config import MAX_REVISIONS_DEFAULT


def recall_memory_node(state: AgentState) -> dict:
    past = recall(state["question"], k=3)
    return {
        "memory_context": past,
        "steps": state.get("steps", []) + [f"memory (recalled {len(past)} past turns)"],
        "revisions": state.get("revisions", 0),
        "max_revisions": state.get("max_revisions", MAX_REVISIONS_DEFAULT),
    }


def remember_node(state: AgentState) -> dict:
    remember(state["question"], state.get("answer", ""))
    return {"steps": state.get("steps", []) + ["memory (stored this turn)"]}


def route_after_supervisor(state: AgentState) -> str:
    return state["plan"]


def route_after_critic(state: AgentState) -> str:
    if state.get("last_verdict_ok", True):
        return "finish"
    if state.get("revisions", 0) >= state.get("max_revisions", MAX_REVISIONS_DEFAULT):
        return "finish"  # cap reached: stop even if not perfect, so the graph always terminates
    return "revise"


def build_graph(with_critic: bool = True):
    """with_critic=False builds a version that skips straight from
    generate -> remember -> END. Used by the eval harness to produce the
    required 'with vs without the critic' metrics comparison."""
    g = StateGraph(AgentState)

    g.add_node("recall_memory", recall_memory_node)
    g.add_node("supervisor", supervisor)
    g.add_node("retriever", retriever_agent)
    g.add_node("web", web_agent)
    g.add_node("data", data_agent)
    g.add_node("code", code_agent)
    g.add_node("generate", generate_agent)
    g.add_node("remember", remember_node)

    g.set_entry_point("recall_memory")
    g.add_edge("recall_memory", "supervisor")

    g.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "retriever": "retriever",
            "web": "web",
            "data": "data",
            "code": "code",
            "finish": "generate",
        },
    )

    for agent_name in ["retriever", "web", "data", "code"]:
        g.add_edge(agent_name, "supervisor")

    if with_critic:
        g.add_node("critic", critic)
        g.add_edge("generate", "critic")
        g.add_conditional_edges(
            "critic",
            route_after_critic,
            {"finish": "remember", "revise": "supervisor"},
        )
    else:
        g.add_edge("generate", "remember")

    g.add_edge("remember", END)

    return g.compile()
