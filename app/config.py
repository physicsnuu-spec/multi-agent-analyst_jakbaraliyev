"""
F1 — Config.

Loads every key from .env (never hard-coded, never committed). Optional
services (Tavily, Langfuse) are detected here so agents can "skip
gracefully" when a key is missing, instead of crashing.

NOTE ON THE LLM PROVIDER: this course uses a teacher-hosted LiteLLM proxy
(an OpenAI-compatible gateway that forwards to Gemini on the backend),
NOT a direct Google API key. That's why we use `ChatOpenAI` /
`OpenAIEmbeddings` pointed at PROXY_BASE_URL below, instead of the
`langchain-google-genai` client. If you ever switch to a real Gemini key
from https://aistudio.google.com/apikey, swap these two clients back to
ChatGoogleGenerativeAI / GoogleGenerativeAIEmbeddings.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root

# --- Required ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")  # actually the proxy key (starts with sk-...)
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Copy .env.example to .env and add the proxy key "
        "your instructor gave you."
    )

PROXY_BASE_URL = os.getenv("PROXY_BASE_URL", "https://saidazam-litellm-proxy.hf.space/gemini")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gemini-flash-lite")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "gemini-embedding")

# --- Optional (system must still run without these) ---
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
HAS_TAVILY = bool(TAVILY_API_KEY)

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
HAS_LANGFUSE = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)

# --- Qdrant ---
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_PATH = os.getenv("QDRANT_PATH", "./data/qdrant_local")
QDRANT_COLLECTION = "documents"

# --- SQL ---
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "./data/company.db")

# --- Shared LLM + embeddings clients, via the teacher's OpenAI-compatible proxy ---
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

llm = ChatOpenAI(
    model=LLM_MODEL_NAME,
    api_key=GEMINI_API_KEY,
    base_url=PROXY_BASE_URL,
    temperature=0,
)

embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL_NAME,
    api_key=GEMINI_API_KEY,
    base_url=PROXY_BASE_URL,
)

# Recursion / step-budget cap so a mis-routing loop can never run forever (F9 "watch out")
MAX_REVISIONS_DEFAULT = 2
GRAPH_RECURSION_LIMIT = 25
