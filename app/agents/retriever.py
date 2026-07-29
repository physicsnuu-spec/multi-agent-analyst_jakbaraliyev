"""
F3 — Retriever agent.

The RAG specialist: returns the top-k relevant chunks from the vector
store for "from your documents" questions (e.g. churn causes, policies).
"""
from app.state import AgentState
from app.vectorstore import get_vectorstore

_vectorstore = None


def _vs():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = get_vectorstore()
    return _vectorstore


def retriever_agent(state: AgentState) -> dict:
    retriever = _vs().as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(state["question"])
    found = [d.page_content for d in docs]
    return {
        "documents": state.get("documents", []) + found,
        "steps": state.get("steps", []) + [f"retriever (found {len(found)} chunks)"],
    }
