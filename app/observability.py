"""
F12 — Observability (Langfuse).

Traces every agent step, tool call, token and cost. Skips gracefully
(returns an empty callback list) if no Langfuse keys are set, so the
graph still runs fine without it.
"""
from app.config import HAS_LANGFUSE, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST


def get_callbacks():
    if not HAS_LANGFUSE:
        return []
    try:
        # Langfuse SDK v3+ moved this from `langfuse.callback` to `langfuse.langchain`,
        # and it now reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST
        # directly from the environment (already set by config.py's load_dotenv()).
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        return [handler]
    except Exception as e:
        print(f"[observability] Langfuse init failed, continuing without tracing: {e}")
        return []
