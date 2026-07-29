"""
F8 — Critic / Verifier.

Checks the drafted answer against the gathered evidence. Approves it, or
sends it back to the supervisor for revision — the quality gate that
catches wrong or unsupported answers before the user sees them.
"""
from pydantic import BaseModel, Field

from app.state import AgentState
from app.config import llm


class Verdict(BaseModel):
    ok: bool = Field(description="True only if the answer is correct AND fully supported by the evidence.")
    reason: str = Field(description="One short sentence explaining the verdict.")


def critic(state: AgentState) -> dict:
    evidence = (
        f"documents: {state.get('documents')}\n"
        f"sql_result: {state.get('sql_result')}\n"
        f"code_result: {state.get('code_result')}"
    )
    prompt = (
        f"Question: {state['question']}\n"
        f"Evidence gathered: {evidence}\n"
        f"Drafted answer: {state.get('answer')}\n\n"
        f"Is the answer correct AND fully supported by the evidence above? "
        f"Reject it if it states a number or fact that isn't in the evidence."
    )
    verdict = llm.with_structured_output(Verdict).invoke(prompt)

    new_revisions = state.get("revisions", 0) + (0 if verdict.ok else 1)
    tag = "approved" if verdict.ok else f"REVISE ({verdict.reason})"

    return {
        "revisions": new_revisions,
        "last_verdict_ok": verdict.ok,
        "steps": state.get("steps", []) + [f"critic -> {tag}"],
    }
