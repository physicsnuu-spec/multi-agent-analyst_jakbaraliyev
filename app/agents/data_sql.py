"""
F5 — Data agent (text-to-SQL).

Writes a SQL query from the plain-English question, runs it against the
real (Chinook) database, and reads back the result. This is the only
agent that can answer numeric / aggregate questions correctly, since an
LLM cannot reliably "know" the exact row counts or sums in a database.

Watch out (per the rubric): the DB user must be read-only in spirit —
we hard-block anything that is not a SELECT before it ever reaches the
database driver.
"""
import re

from langchain_community.utilities import SQLDatabase

from app.state import AgentState
from app.config import llm, SQLITE_DB_PATH

_db = None

# Anything containing these keywords is rejected outright, even inside a SELECT
# (e.g. a subquery smuggling a DDL/DML statement via a semicolon).
_FORBIDDEN = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|TRUNCATE|ATTACH|REPLACE)\b",
    re.IGNORECASE,
)


def _get_db() -> SQLDatabase:
    global _db
    if _db is None:
        _db = SQLDatabase.from_uri(f"sqlite:///{SQLITE_DB_PATH}")
    return _db


def _clean_sql(raw: str) -> str:
    """The LLM sometimes wraps SQL in markdown fences — strip them."""
    text = raw.strip()
    text = re.sub(r"^```(sql)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    # keep only the first statement to prevent statement-stacking via ';'
    return text.split(";")[0].strip()


def data_agent(state: AgentState) -> dict:
    db = _get_db()
    prompt = (
        f"You are a SQLite expert. Given this schema:\n{db.get_table_info()}\n\n"
        f"Write ONE single read-only SELECT query (SQLite dialect) that answers: "
        f"{state['question']}\n"
        f"IMPORTANT: when the query joins two or more tables, ALWAYS qualify every column "
        f"name with its table name or alias (e.g. `Track.AlbumId`, not just `AlbumId`) to "
        f"avoid 'ambiguous column name' errors on columns that exist in multiple tables.\n"
        f"IMPORTANT: when counting entities from the 'one' side of a one-to-many join (e.g. "
        f"counting albums while joined to tracks), you MUST use COUNT(DISTINCT ...) on that "
        f"table's primary key. A plain COUNT() after a join counts the joined ROWS (inflated "
        f"by the fan-out), not the distinct entities -- this is a common and serious bug.\n"
        f"Return ONLY the raw SQL, no explanation, no markdown fences."
    )
    raw_sql = llm.invoke(prompt).content
    sql = _clean_sql(raw_sql)

    # --- read-only guard ---
    if not sql.lower().startswith("select"):
        return {
            "sql_result": "REJECTED: generated query was not a SELECT statement.",
            "steps": state.get("steps", []) + ["data/sql (blocked: not a SELECT)"],
        }
    if _FORBIDDEN.search(sql):
        return {
            "sql_result": "REJECTED: generated query contained a forbidden keyword.",
            "steps": state.get("steps", []) + ["data/sql (blocked: forbidden keyword)"],
        }

    try:
        result = db.run(sql)
    except Exception as e:
        result = f"SQL execution error: {e}"

    return {
        "sql_result": f"SQL: {sql}\nResult: {result}",
        "steps": state.get("steps", []) + [f"data/sql: {sql}"],
    }
