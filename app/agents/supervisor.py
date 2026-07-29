"""
F7 — Supervisor / Router.

The manager: reads the question and what's been collected so far, and
decides which specialist runs next, or that enough evidence is in and
it's time to draft the final answer ("finish").
"""
from pydantic import BaseModel, Field
from typing import Literal

from app.state import AgentState
from app.config import llm


class Route(BaseModel):
    next: Literal["retriever", "web", "data", "code", "finish"] = Field(
        description="Which specialist should run next, or 'finish' if enough evidence has been "
        "gathered to answer the question."
    )
    reasoning: str = Field(description="One short sentence explaining the choice.")


ROUTING_GUIDE = """You are the supervisor of a multi-agent analyst team. Route to:
- "retriever": the question is about company documents, policies, product info, or "why" questions.
- "web": the question needs current/external information not in the local documents or database.
- "data": the question asks for a count, sum, average, or any number that must come from the database
  (customers, invoices, tracks, revenue, etc.).
- "code": the question needs a calculation, comparison, or aggregation over numbers already
  gathered (e.g. combining sql_result with something else, or general math).
- "finish": you already have enough evidence (documents / sql_result / code_result) to answer.

Never route to the same agent twice in a row unless nothing has been collected yet.
If the question has multiple parts (e.g. "how many X, and why"), route to the agents needed for
EACH part before finishing.
"""


def supervisor(state: AgentState) -> dict:
    collected = state.get("steps", [])
    evidence_summary = (
        f"documents: {len(state.get('documents', []))} chunks | "
        f"sql_result: {'yes' if state.get('sql_result') else 'no'} | "
        f"code_result: {'yes' if state.get('code_result') else 'no'}"
    )

    prompt = (
        f"{ROUTING_GUIDE}\n\n"
        f"Question: {state['question']}\n"
        f"Steps so far: {collected}\n"
        f"Evidence so far: {evidence_summary}\n\n"
        f"Decide the next step."
    )
    decision = llm.with_structured_output(Route).invoke(prompt)

    return {
        "plan": decision.next,
        "steps": state.get("steps", []) + [f"supervisor -> {decision.next} ({decision.reasoning})"],
    }
