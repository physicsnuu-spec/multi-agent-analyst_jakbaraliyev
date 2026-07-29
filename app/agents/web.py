"""
F4 — Web agent.

A Tavily web-search specialist for questions outside the local documents
(e.g. "what are current industry trends"). Skips gracefully — and never
crashes the graph — if no TAVILY_API_KEY is set.
"""
from app.state import AgentState
from app.config import TAVILY_API_KEY, HAS_TAVILY


def web_agent(state: AgentState) -> dict:
    if not HAS_TAVILY:
        return {
            "steps": state.get("steps", []) + ["web (skipped: no TAVILY_API_KEY set)"],
        }

    from tavily import TavilyClient

    client = TavilyClient(api_key=TAVILY_API_KEY)
    try:
        hits = client.search(state["question"], max_results=4)["results"]
        found = [h["content"] for h in hits]
    except Exception as e:
        return {
            "steps": state.get("steps", []) + [f"web (error: {e})"],
        }

    return {
        "documents": state.get("documents", []) + found,
        "steps": state.get("steps", []) + [f"web (found {len(found)} results)"],
    }
