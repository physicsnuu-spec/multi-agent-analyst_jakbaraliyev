"""
F1 — Shared state.

One AgentState flows through every node in the graph. Every agent reads
the parts it needs and returns only the keys it updates — LangGraph merges
the update into the shared state automatically.
"""
from typing import TypedDict, List, Optional


class AgentState(TypedDict, total=False):
    # the user's question for this turn
    question: str

    # supervisor's routing decision for the current step ("retriever"|"web"|"data"|"code"|"finish")
    plan: str

    # evidence collected by specialist agents
    documents: List[str]          # from retriever + web agents
    sql_result: Optional[str]     # from the data/SQL agent
    code_result: Optional[str]    # from the code agent

    # memory: relevant past turns pulled in for this question
    memory_context: List[str]

    # the draft / final answer
    answer: str

    # bookkeeping
    steps: List[str]              # human-readable trace of every node visited, in order
    revisions: int                # how many times the critic has sent the answer back
    max_revisions: int            # hard cap so the graph always terminates
    last_verdict_ok: bool         # the critic's most recent verdict, used for routing
