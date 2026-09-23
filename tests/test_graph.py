import sqlite3

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from sql_rag_router.app import Assistant
from sql_rag_router.config import Settings
from tests.conftest import ScriptedChatModel, route, tool_call


def _count(db_path, table):
    with sqlite3.connect(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# -- routing to each specialist (offline model) ----------------------------------------
def test_sql_question_goes_through_guardrail_and_executes(assistant):
    res = assistant.ask("What was the total revenue per month?")
    assert res.route == "sql"
    assert res.tools == ["run_sql"]
    assert len(res.rows) == 12 and res.sql[0].endswith("LIMIT 50")
    assert "```sql" in res.answer


def test_docs_question_cites_sources(assistant):
    res = assistant.ask("How long is the return window?")
    assert res.route == "docs"
    assert res.sources[0] == "returns-and-refunds-policy.md#Return window"
    assert "30 days" in res.answer and "[returns-and-refunds-policy.md#Return window]" in res.answer


def test_support_question_uses_support_tools(assistant, delivered_order):
    res = assistant.ask(f"Where is my order {delivered_order['order_id']}?")
    assert res.route == "support"
    assert res.tools == ["get_order_status"]
    assert "delivered" in res.answer


def test_support_ticket_is_written(assistant, settings):
    res = assistant.ask("My Pulse Smartwatch stopped charging")
    assert res.tools == ["create_support_ticket"]
    assert _count(settings.db_path, "support_tickets") == 1


# -- guardrail + retry loop (scripted model) ---------------------------------------------
def test_guardrail_rejects_then_model_retries(settings):
    llm = ScriptedChatModel(
        responses=[
            route("sql"),
            tool_call("run_sql", query="DELETE FROM orders"),  # blocked by guardrail
            tool_call("run_sql", query="SELECT COUNT(*) AS n FROM orders"),  # retry, allowed
            AIMessage("There are 600 orders."),
        ]
    )
    assistant = Assistant(settings, llm=llm)
    res = assistant.ask("How many orders are there?")
    assert res.blocked_sql == ["DELETE FROM orders"]
    assert res.rows == [(600,)]
    assert res.answer == "There are 600 orders."
    assert _count(settings.db_path, "orders") == 600
    # The model saw the rejection reason on its retry
    retry_prompt = llm.calls[2]
    assert "Rejected by SQL guardrail" in retry_prompt[-1].content


def test_tool_budget_stops_runaway_loops(settings):
    responses = [route("docs")] + [tool_call("search_docs", query="x") for _ in range(10)]
    assistant = Assistant(settings, llm=ScriptedChatModel(responses=responses))
    res = assistant.ask("Loop forever please")
    assert "tool-call budget" in res.answer


# -- human in the loop ---------------------------------------------------------------------
def test_refund_pauses_for_approval_then_executes(assistant, settings, delivered_order):
    thread = assistant.new_thread()
    order_id = delivered_order["order_id"]
    res = assistant.ask(f"Please refund 20 EUR on order {order_id}, box was dented", thread)
    assert res.pending_approval["refunds"][0]["order_id"] == order_id
    assert _count(settings.db_path, "refunds") == 0  # nothing happens before approval

    res = assistant.resume(thread, {"approved": True, "reviewer": "Ana (supervisor)"})
    assert res.pending_approval is None
    assert "approved by Ana (supervisor)" in res.answer
    with sqlite3.connect(settings.db_path) as conn:
        row = conn.execute("SELECT order_id, amount_eur, approved_by FROM refunds").fetchone()
    assert row == (order_id, 20.0, "Ana (supervisor)")


def test_rejected_refund_is_not_executed(assistant, settings, delivered_order):
    thread = assistant.new_thread()
    assistant.ask(f"Refund 20 EUR on order {delivered_order['order_id']} please", thread)
    res = assistant.resume(thread, {"approved": False, "note": "Customer already compensated"})
    assert "rejected" in res.answer
    assert _count(settings.db_path, "refunds") == 0


def test_invalid_refund_never_reaches_the_human(assistant, delivered_order):
    too_much = delivered_order["total_eur"] + 1000
    res = assistant.ask(f"Refund {too_much:.0f} EUR on order {delivered_order['order_id']}")
    assert res.pending_approval is None
    assert "exceeds the refundable balance" in res.answer


# -- memory (checkpointer) ----------------------------------------------------------------
def test_conversation_memory_is_per_thread(settings):
    llm = ScriptedChatModel(
        responses=[
            route("docs"),
            AIMessage("Returns are accepted for 30 days."),
            route("docs"),
            AIMessage("Business customers get 45 days."),
        ]
    )
    assistant = Assistant(settings, llm=llm)
    thread = assistant.new_thread()
    assistant.ask("How long can I return things?", thread)
    assistant.ask("And for business customers?", thread)

    second_router_prompt = llm.calls[2]
    texts = [m.content for m in second_router_prompt]
    assert "How long can I return things?" in texts
    assert "Returns are accepted for 30 days." in texts
    assert len(assistant.history(thread)) == 4
    assert assistant.history(assistant.new_thread()) == []


def test_sqlite_checkpointer_survives_restart(tmp_path, settings):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    persistent = Settings(**{**settings.__dict__, "checkpoint_db": tmp_path / "ckpt.sqlite"})
    first = Assistant(persistent)
    thread = first.new_thread()
    first.ask("How long is the return window?", thread)

    second = Assistant(persistent)  # new process, same checkpoint file
    history = second.history(thread)
    assert isinstance(history[0], HumanMessage)
    assert history[0].content == "How long is the return window?"


def test_graph_exports_mermaid(assistant):
    mermaid = assistant.mermaid()
    for node in ("router", "sql_guardrail", "sql_execute", "docs_tools", "refund_approval"):
        assert node in mermaid


def test_committed_graph_diagram_is_up_to_date(assistant):
    from sql_rag_router.config import PROJECT_ROOT

    committed = (PROJECT_ROOT / "docs" / "graph.md").read_text()
    assert assistant.mermaid() in committed, (
        "run: sqlrag --provider offline graph --out docs/graph.md"
    )
