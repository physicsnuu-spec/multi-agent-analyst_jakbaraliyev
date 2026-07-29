"""
Generate node — drafts the final answer from whatever evidence the
specialist agents have collected (documents, sql_result, code_result,
memory_context). Runs right before the critic checks it.
"""
from app.state import AgentState
from app.config import llm


def generate_agent(state: AgentState) -> dict:
    evidence_parts = []
    if state.get("documents"):
        evidence_parts.append("Retrieved documents:\n" + "\n---\n".join(state["documents"]))
    if state.get("sql_result"):
        evidence_parts.append("Database result:\n" + state["sql_result"])
    if state.get("code_result"):
        evidence_parts.append("Code execution result:\n" + state["code_result"])
    if state.get("memory_context"):
        evidence_parts.append("Relevant past turns:\n" + "\n---\n".join(state["memory_context"]))

    evidence = "\n\n".join(evidence_parts) if evidence_parts else "(no evidence collected)"

    prompt = (
        f"Answer the user's question using ONLY the evidence below. Be concise and specific. "
        f"If the evidence includes numbers, quote them exactly.\n\n"
        f"Question: {state['question']}\n\nEvidence:\n{evidence}\n\nAnswer:"
    )
    answer = llm.invoke(prompt).content

    return {
        "answer": answer,
        "steps": state.get("steps", []) + ["generate (drafted answer)"],
    }
