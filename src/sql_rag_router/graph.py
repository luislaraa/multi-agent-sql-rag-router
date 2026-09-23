"""The LangGraph supervisor graph.

    START -> router --(sql)-----> sql_agent <-> sql_guardrail -> sql_execute -> sql_agent -> END
                    --(docs)----> docs_agent <-> docs_tools                               -> END
                    --(support)-> support_agent <-> support_tools                         -> END
                                              \\-> refund_approval (interrupt, human) ->/

Every specialist is an explicit tool-calling loop (agent node -> tool node -> agent node),
bounded by a per-turn tool budget. State is persisted by a checkpointer, which gives the
conversation memory across turns and makes the human-in-the-loop interrupt resumable.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from typing_extensions import NotRequired, TypedDict

from .prompts import DOCS_PROMPT, ROUTER_PROMPT, SQL_PROMPT, SUPPORT_PROMPT
from .sql_guard import SalesDatabase
from .support_desk import SupportDesk
from .tools import REFUND_TOOL, make_docs_tool, make_sql_tool, make_support_tools

Route = Literal["sql", "docs", "support"]


class RouteDecision(BaseModel):
    """Choose the specialist that should handle the user's latest message."""

    route: Route = Field(description="sql, docs or support")
    reason: str = Field(description="One short sentence explaining the choice.")


class RouterState(TypedDict):
    """Typed graph state. ``messages`` is append-only via the add_messages reducer."""

    messages: Annotated[list[AnyMessage], add_messages]
    route: NotRequired[Route]
    route_reason: NotRequired[str]
    approved_sql: NotRequired[list[dict[str, str]]]  # queries that passed the guardrail


@dataclass
class Components:
    llm: BaseChatModel
    db: SalesDatabase
    retriever: BaseRetriever
    desk: SupportDesk
    max_tool_rounds: int = 4
    history_messages: int = 10


# ---------------------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------------------
def _turn_start(messages: list[AnyMessage]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return i
    return 0


def current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Messages produced after the latest user message."""
    return messages[_turn_start(messages) + 1 :]


def conversation_history(messages: list[AnyMessage], limit: int = 10) -> list[AnyMessage]:
    """User messages and final assistant answers only (no tool traffic), most recent last.

    Tool calls from earlier turns belong to other specialists and tools, so they are not
    replayed; this also keeps provider-specific tool-call pairing rules satisfied."""
    kept = [
        m
        for m in messages
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)
    ]
    return kept[-limit:]


def specialist_view(messages: list[AnyMessage], limit: int = 10) -> list[AnyMessage]:
    """Prior conversation (answers only) + the full tool loop of the current turn."""
    start = _turn_start(messages)
    return conversation_history(messages[: start + 1], limit) + messages[start + 1 :]


def tool_rounds(messages: list[AnyMessage]) -> int:
    return sum(1 for m in current_turn(messages) if isinstance(m, AIMessage) and m.tool_calls)


def _parse_decision(value: Any) -> tuple[bool, str, str]:
    """Normalise a resume value into (approved, reviewer, note)."""
    if isinstance(value, dict):
        return (
            bool(value.get("approved")),
            str(value.get("reviewer") or "human reviewer"),
            str(value.get("note") or ""),
        )
    if isinstance(value, str):
        return value.strip().lower() in {"y", "yes", "approve", "approved"}, "human reviewer", ""
    return bool(value), "human reviewer", ""


# ---------------------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------------------
def build_graph(c: Components, checkpointer=None):
    sql_tool = make_sql_tool(c.db)
    docs_tool = make_docs_tool(c.retriever)
    support_tools = make_support_tools(c.desk)
    executable_support = [t for name, t in support_tools.items() if name != REFUND_TOOL]

    router_llm = c.llm.with_structured_output(RouteDecision)
    sql_llm = c.llm.bind_tools([sql_tool])
    docs_llm = c.llm.bind_tools([docs_tool])
    support_llm = c.llm.bind_tools(list(support_tools.values()))
    sql_system = SQL_PROMPT.format(schema=c.db.schema_description())

    # -- supervisor ------------------------------------------------------------------
    def router(state: RouterState) -> dict:
        history = conversation_history(state["messages"], c.history_messages)
        decision = router_llm.invoke([SystemMessage(ROUTER_PROMPT), *history])
        if not isinstance(decision, RouteDecision):  # model did not call the schema tool
            decision = RouteDecision(route="support", reason="Router fallback: no decision.")
        return {"route": decision.route, "route_reason": decision.reason, "approved_sql": []}

    # -- SQL analyst -----------------------------------------------------------------
    def sql_agent(state: RouterState) -> dict:
        view = specialist_view(state["messages"], c.history_messages)
        return {"messages": [sql_llm.invoke([SystemMessage(sql_system), *view])]}

    def sql_guardrail(state: RouterState) -> dict:
        """Validate every proposed query before anything touches the database."""
        approved, rejected = [], []
        for call in state["messages"][-1].tool_calls:
            query = str(call["args"].get("query", ""))
            check = c.db.validate(query) if call["name"] == sql_tool.name else None
            if check is not None and check.ok:
                approved.append({"id": call["id"], "sql": check.sql})
                continue
            reason = check.reason if check is not None else f"Unknown tool '{call['name']}'."
            rejected.append(
                ToolMessage(
                    content=f"Rejected by SQL guardrail: {reason} Rewrite the query.",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                    artifact={"sql": query, "error": reason, "blocked": True},
                )
            )
        return {"messages": rejected, "approved_sql": approved}

    def sql_execute(state: RouterState) -> dict:
        out = []
        for item in state.get("approved_sql", []):
            try:
                result = c.db.run(item["sql"], validate=False)  # engine guard still applies
                content, status = result.to_text(), "success"
                artifact = {"sql": result.sql, "columns": result.columns, "rows": result.rows}
            except sqlite3.Error as err:
                content, status = f"SQLite error: {err}. Fix the query.", "error"
                artifact = {"sql": item["sql"], "error": str(err)}
            out.append(
                ToolMessage(
                    content=content,
                    tool_call_id=item["id"],
                    name=sql_tool.name,
                    status=status,
                    artifact=artifact,
                )
            )
        return {"messages": out, "approved_sql": []}

    # -- document RAG agent ------------------------------------------------------------
    def docs_agent(state: RouterState) -> dict:
        view = specialist_view(state["messages"], c.history_messages)
        return {"messages": [docs_llm.invoke([SystemMessage(DOCS_PROMPT), *view])]}

    # -- support agent -----------------------------------------------------------------
    def support_agent(state: RouterState) -> dict:
        view = specialist_view(state["messages"], c.history_messages)
        return {"messages": [support_llm.invoke([SystemMessage(SUPPORT_PROMPT), *view])]}

    def refund_approval(state: RouterState) -> dict:
        """Human-in-the-loop gate. Pauses the graph with interrupt() until a person decides.

        On resume LangGraph re-runs this node from the top, so everything before
        interrupt() must be side-effect free (it only reads)."""
        calls = state["messages"][-1].tool_calls
        proposals = []
        for call in calls:
            if call["name"] != REFUND_TOOL:
                continue
            args = call["args"]
            problem = c.desk.check_refund(
                int(args.get("order_id", 0)), float(args.get("amount_eur", 0))
            )
            proposals.append({"id": call["id"], **args, "problem": problem})

        valid = [p for p in proposals if p["problem"] is None]
        decision = None
        if valid:
            decision = interrupt(
                {
                    "action": REFUND_TOOL,
                    "question": "Approve these refunds?",
                    "refunds": [
                        {k: p[k] for k in ("order_id", "amount_eur", "reason") if k in p}
                        for p in valid
                    ],
                }
            )
        approved, reviewer, note = _parse_decision(decision)

        out = []
        by_id = {p["id"]: p for p in proposals}
        for call in calls:
            if call["name"] != REFUND_TOOL:  # other tools in the same message run normally
                out.append(support_tools[call["name"]].invoke(call))
                continue
            p = by_id[call["id"]]
            if p["problem"]:
                text, status = f"Refund not possible: {p['problem']}", "error"
            elif approved:
                refund_id = c.desk.issue_refund(
                    int(p["order_id"]), float(p["amount_eur"]), str(p.get("reason", "")), reviewer
                )
                text = (
                    f"Refund #{refund_id} of {float(p['amount_eur']):.2f} EUR for order "
                    f"{p['order_id']} approved by {reviewer} and issued."
                )
                status = "success"
            else:
                text = "Refund rejected by the human reviewer." + (f" Note: {note}" if note else "")
                status = "error"
            out.append(
                ToolMessage(
                    content=text,
                    tool_call_id=call["id"],
                    name=REFUND_TOOL,
                    status=status,
                    artifact={"approved": approved and not p["problem"]},
                )
            )
        return {"messages": out}

    def give_up(state: RouterState) -> dict:
        return {
            "messages": [
                AIMessage(
                    "Sorry, I could not complete this request within my tool-call budget. "
                    "Please rephrase it or ask for a human agent."
                )
            ]
        }

    # -- conditional edges -------------------------------------------------------------
    def _next(state: RouterState, tools_node: str) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return END
        if tool_rounds(state["messages"]) > c.max_tool_rounds:
            return "give_up"
        return tools_node

    def after_sql_agent(state: RouterState) -> str:
        return _next(state, "sql_guardrail")

    def after_guardrail(state: RouterState) -> str:
        return "sql_execute" if state.get("approved_sql") else "sql_agent"

    def after_docs_agent(state: RouterState) -> str:
        return _next(state, "docs_tools")

    def after_support_agent(state: RouterState) -> str:
        nxt = _next(state, "support_tools")
        if nxt == "support_tools" and any(
            call["name"] == REFUND_TOOL for call in state["messages"][-1].tool_calls
        ):
            return "refund_approval"
        return nxt

    builder = StateGraph(RouterState)
    builder.add_node("router", router)
    builder.add_node("sql_agent", sql_agent)
    builder.add_node("sql_guardrail", sql_guardrail)
    builder.add_node("sql_execute", sql_execute)
    builder.add_node("docs_agent", docs_agent)
    builder.add_node("docs_tools", ToolNode([docs_tool], handle_tool_errors=True))
    builder.add_node("support_agent", support_agent)
    builder.add_node("support_tools", ToolNode(executable_support, handle_tool_errors=True))
    builder.add_node("refund_approval", refund_approval)
    builder.add_node("give_up", give_up)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        lambda s: s["route"],
        {"sql": "sql_agent", "docs": "docs_agent", "support": "support_agent"},
    )
    builder.add_conditional_edges("sql_agent", after_sql_agent, ["sql_guardrail", "give_up", END])
    builder.add_conditional_edges("sql_guardrail", after_guardrail, ["sql_execute", "sql_agent"])
    builder.add_edge("sql_execute", "sql_agent")
    builder.add_conditional_edges("docs_agent", after_docs_agent, ["docs_tools", "give_up", END])
    builder.add_edge("docs_tools", "docs_agent")
    builder.add_conditional_edges(
        "support_agent",
        after_support_agent,
        ["support_tools", "refund_approval", "give_up", END],
    )
    builder.add_edge("support_tools", "support_agent")
    builder.add_edge("refund_approval", "support_agent")
    builder.add_edge("give_up", END)

    return builder.compile(checkpointer=checkpointer, name="sql_rag_router")
