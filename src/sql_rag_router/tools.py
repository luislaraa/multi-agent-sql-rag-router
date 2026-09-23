"""LangChain tools exposed to the specialist agents.

Each factory closes over its dependency (database, retriever, support desk) so the
tools stay pure functions from the LLM's point of view.
"""

from __future__ import annotations

from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool

from .retrieval import citation
from .sql_guard import GuardrailViolation, SalesDatabase
from .support_desk import SupportDesk

REFUND_TOOL = "issue_refund"


def make_sql_tool(db: SalesDatabase) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def run_sql(query: str) -> tuple[str, dict]:
        """Run ONE read-only SQLite SELECT query against the sales database and return the rows.

        Use only the tables and columns in the schema you were given. Aggregate in SQL
        rather than fetching raw rows. Results are capped by a LIMIT.
        """
        # In the graph, queries are validated by the sql_guardrail node before this
        # runs; validating again here keeps the tool safe if it is used on its own.
        try:
            result = db.run(query)
        except GuardrailViolation as err:
            return f"Rejected by SQL guardrail: {err}", {"sql": query, "error": str(err)}
        artifact = {"sql": result.sql, "columns": result.columns, "rows": result.rows}
        return result.to_text(), artifact

    return run_sql


def make_docs_tool(retriever: BaseRetriever) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def search_docs(query: str) -> tuple[str, dict]:
        """Search Quokka Gadgets company documents (policies, product sheets, support handbook).

        Returns the most relevant sections, each prefixed with a citation you must quote.
        """
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant documents found.", {"sources": []}
        blocks = [f"[{citation(d)}]\n{d.page_content}" for d in docs]
        return "\n\n".join(blocks), {"sources": [citation(d) for d in docs]}

    return search_docs


def make_support_tools(desk: SupportDesk) -> dict[str, BaseTool]:
    """Support tools. ``issue_refund`` is schema-only: it is executed by the
    human-approval node, never by the ToolNode, so it cannot bypass review."""

    @tool
    def get_order_status(order_id: int) -> str:
        """Look up the status, date, total and refunded amount of an order by its number."""
        order = desk.order_summary(order_id)
        if order is None:
            return f"Order {order_id} was not found."
        return (
            f"Order {order['order_id']}: status={order['status']}, date={order['order_date']}, "
            f"total={order['total_eur']:.2f} EUR, already refunded={order['refunded_eur']:.2f} EUR"
        )

    @tool
    def create_support_ticket(
        subject: str, description: str, priority: str = "normal", order_id: int | None = None
    ) -> str:
        """Open a support ticket for a human agent. priority is one of: low, normal, high."""
        ticket_id = desk.create_ticket(subject, description, priority, order_id)
        return f"Ticket #{ticket_id} created with priority '{priority}'."

    @tool(REFUND_TOOL)
    def issue_refund(order_id: int, amount_eur: float, reason: str) -> str:
        """Refund part or all of an order to the customer. Requires human approval,
        which the system requests automatically after you call this tool."""
        raise RuntimeError("issue_refund must be executed by the refund_approval node.")

    return {t.name: t for t in (get_order_status, create_support_ticket, issue_refund)}
