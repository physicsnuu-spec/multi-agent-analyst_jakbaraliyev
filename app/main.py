"""
F13 — Streaming frontend  &  F14 — Deployment.

NOTE on scope: the project guide's "gold standard" for F13 is a Next.js
UI. Given the one-day build timeline for this submission, we use Gradio
instead — it lets us satisfy BOTH F13 (live multi-agent trace) and F14
(public link) with one tool. This trade-off is called out in the README.

Two ways to run this:
  - LOCAL, quick demo:  python -m app.main
    (binds to 127.0.0.1 + opens a temporary gradio.live tunnel)
  - DEPLOYED on Render: Render sets the PORT env var and routes traffic
    to it, so we bind to 0.0.0.0:$PORT instead and skip the gradio.live
    tunnel (Render's own URL is the permanent public link).
"""
import os
import gradio as gr

from app.graph.build_graph import build_graph
from app.observability import get_callbacks
from app.config import GRAPH_RECURSION_LIMIT, QDRANT_COLLECTION
from app.vectorstore import ingest_documents, get_vectorstore

_graph = None

# Render (and most PaaS platforms) set PORT automatically. Its presence is
# what tells us "we're deployed", vs. "someone ran this locally".
IS_DEPLOYED = "PORT" in os.environ
PORT = int(os.environ.get("PORT", 7860))


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph(with_critic=True)
    return _graph


def _auto_ingest_if_empty():
    """On a fresh deploy the vector store is empty (Render's disk isn't
    persistent across deploys), so we ingest automatically at startup
    instead of relying on someone clicking the button first."""
    try:
        vectorstore = get_vectorstore()
        existing = vectorstore.client.count(collection_name=QDRANT_COLLECTION).count
        if existing == 0:
            n = ingest_documents()
            print(f"[startup] Auto-ingested {n} chunks (vector store was empty).")
        else:
            print(f"[startup] Vector store already has {existing} chunks, skipping ingest.")
    except Exception as e:
        print(f"[startup] Auto-ingest check failed (non-fatal): {e}")


def chat_fn(message, history):
    graph = _get_graph()
    state = {
        "question": message,
        "documents": [],
        "steps": [],
        "revisions": 0,
    }

    config = {"recursion_limit": GRAPH_RECURSION_LIMIT, "callbacks": get_callbacks()}

    trace_lines = []
    seen = 0
    final_answer = "(no answer produced)"

    try:
        for state_snapshot in graph.stream(state, config=config, stream_mode="values"):
            steps_so_far = state_snapshot.get("steps", [])
            for line in steps_so_far[seen:]:
                trace_lines.append(f"- {line}")
            seen = len(steps_so_far)

            partial = "### \U0001F9E9 Agent trace (live)\n" + "\n".join(trace_lines)
            yield partial

            if state_snapshot.get("answer"):
                final_answer = state_snapshot["answer"]
    except Exception as e:
        yield f"\u26a0\ufe0f Error while running the agent graph: {e}"
        return

    trace_text = "### \U0001F9E9 Agent trace\n" + "\n".join(trace_lines)
    final_text = f"{trace_text}\n\n---\n### \u2705 Answer\n{final_answer}"
    yield final_text


def ingest_button_fn():
    try:
        n = ingest_documents()
        return f"Ingested {n} chunks into the vector store. You can now ask questions."
    except Exception as e:
        return f"Ingestion failed: {e}"


with gr.Blocks(title="Multi-Agent AI Analyst") as demo:
    gr.Markdown(
        "# \U0001F9E0 Multi-Agent AI Analyst\n"
        "Ask a question. A supervisor routes it to the right specialist "
        "(retriever / web / data-SQL / code), a critic checks the answer, "
        "and you can watch the live trace below."
    )
    with gr.Row():
        ingest_btn = gr.Button("1\ufe0f\u20e3 Ingest documents (run once)")
    ingest_output = gr.Markdown()
    ingest_btn.click(ingest_button_fn, outputs=ingest_output)

    chat = gr.ChatInterface(
        fn=chat_fn,
        examples=[
            "How many customers does Chinook have?",
            "What are the main reasons customers churn from Chinook?",
            "How many albums are there and what's the average tracks per album?",
        ],
    )

if __name__ == "__main__":
    _auto_ingest_if_empty()

    if IS_DEPLOYED:
        demo.launch(server_name="0.0.0.0", server_port=PORT)
    else:
        demo.launch(share=True)