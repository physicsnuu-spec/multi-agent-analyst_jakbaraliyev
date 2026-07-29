"""
Smoke tests — fast checks that don't require a live Gemini key/network.
Run with: pytest tests/ -v

These check structure & safety guards; they do NOT test LLM output
quality (that's what eval/run_eval.py is for, and it needs a real key).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# a dummy key lets app.config import without raising (no real calls are made here)
os.environ.setdefault("GEMINI_API_KEY", "test_dummy_key_for_smoke_tests")


def test_graph_compiles_with_critic():
    from app.graph.build_graph import build_graph

    g = build_graph(with_critic=True)
    nodes = set(g.get_graph().nodes.keys())
    assert {"supervisor", "critic", "retriever", "web", "data", "code", "generate"}.issubset(nodes)


def test_graph_compiles_without_critic():
    from app.graph.build_graph import build_graph

    g = build_graph(with_critic=False)
    nodes = set(g.get_graph().nodes.keys())
    assert "critic" not in nodes


def test_sql_guard_blocks_non_select():
    from app.agents.data_sql import _clean_sql, _FORBIDDEN

    sql = _clean_sql("DELETE FROM Customer")
    assert not sql.lower().startswith("select")


def test_sql_guard_strips_statement_stacking():
    from app.agents.data_sql import _clean_sql

    sql = _clean_sql("SELECT * FROM Customer; DROP TABLE Customer;")
    assert "drop" not in sql.lower()


def test_sql_guard_allows_plain_select():
    from app.agents.data_sql import _clean_sql, _FORBIDDEN

    sql = _clean_sql("```sql\nSELECT COUNT(*) FROM Customer;\n```")
    assert sql.lower().startswith("select")
    assert not _FORBIDDEN.search(sql)


def test_code_sandbox_runs_normal_code():
    from app.agents.code_agent import _run_sandboxed

    assert _run_sandboxed("print(2 + 2)") == "4"


def test_code_sandbox_enforces_timeout():
    from app.agents.code_agent import _run_sandboxed

    result = _run_sandboxed("while True: pass")
    assert "timeout" in result.lower() or "runtime cap" in result.lower()


def test_database_has_expected_tables():
    from app.agents.data_sql import _get_db

    db = _get_db()
    tables = db.get_usable_table_names()
    assert "Customer" in tables
    assert "Invoice" in tables


def test_database_returns_correct_customer_count():
    from app.agents.data_sql import _get_db

    db = _get_db()
    result = db.run("SELECT COUNT(*) FROM Customer")
    assert "59" in result
