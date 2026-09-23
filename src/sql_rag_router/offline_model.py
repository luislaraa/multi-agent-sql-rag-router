"""A deterministic, rule-based chat model that speaks the LangChain tool-calling protocol.

It exists so the whole graph (routing, tool calls, guardrail, interrupts, memory) can run
in CI and on a laptop without API keys. It is NOT a benchmark model: its routing is keyword
based and its SQL comes from a tiny rule-based parser. Scores obtained with it only prove
that the pipeline works end to end; see the README for real-model evaluation.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from .seed import CITIES, PRODUCTS

# ---------------------------------------------------------------------------------------
# Routing rules
# ---------------------------------------------------------------------------------------
_SUPPORT_STRONG = re.compile(
    r"refund|money back|ticket|password|log ?in|account|charged twice|broken|stopped working|"
    r"not working|dead on arrival|complain|speak to|human agent|where is my order|"
    r"(status of|track) (my )?order|order (#|number |no\.? )?\d+|#\d+"
)
_DOCS = re.compile(
    r"polic|warrant|return|shipping|ship to|deliver|battery|water|ipx|atm\b|spec|weigh|"
    r"opening hours|support hours|open on|care\+|compatib|in the box|canary|express|"
    r"response time|priority|how long|how much does .* cost|charg(e|ing) time|swim"
)
_SQL = re.compile(
    r"revenue|sales|sold|how many|number of|top \d+|\btop\b|best|average|total|per month|"
    r"by month|monthly|trend|which (rep|region|city|product|category)|most|highest|lowest|"
    r"units|count|percentage|share of"
)


def keyword_route(text: str) -> str:
    t = text.lower()
    if _SUPPORT_STRONG.search(t):
        return "support"
    sql_hits, docs_hits = len(_SQL.findall(t)), len(_DOCS.findall(t))
    if sql_hits == docs_hits == 0:
        return "support"
    return "sql" if sql_hits > docs_hits else "docs"


# ---------------------------------------------------------------------------------------
# Tiny rule-based text-to-SQL
# ---------------------------------------------------------------------------------------
_REVENUE_SUM = "SUM(oi.quantity * oi.unit_price * (1 - oi.discount))"
_REVENUE = f"ROUND({_REVENUE_SUM}, 2)"
_MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_CATEGORIES = {
    "laptop": "laptops",
    "monitor": "monitors",
    "audio": "audio",
    "wearable": "wearables",
    "accessor": "accessories",
}
_DIMENSIONS = [  # (regex, select expression, alias, required join)
    (
        r"per month|by month|monthly|each month|month by month",
        "strftime('%Y-%m', o.order_date)",
        "month",
        None,
    ),
    (r"\bregion", "r.region", "region", "r"),
    (r"\brep\b|reps\b|salesperson|seller|sales rep", "r.name", "rep", "r"),
    (r"categor", "p.category", "category", "p"),
    (r"product", "p.name", "product", "p"),
    (r"\bcit(y|ies)", "c.city", "city", "c"),
    (r"segment", "c.segment", "segment", "c"),
]


def rule_based_sql(question: str) -> str | None:
    q = question.lower()
    joins: set[str] = set()
    where: list[str] = []

    # Pure customer counts come from the customers table alone.
    if re.search(r"how many customers|number of customers", q) and "order" not in q:
        city = next((c for c in CITIES if c.lower() in q), None)
        if "per city" in q or "by city" in q or "each city" in q:
            return (
                "SELECT city, COUNT(*) AS customers FROM customers "
                "GROUP BY city ORDER BY customers DESC"
            )
        cond = f" WHERE city = '{city}'" if city else ""
        if "business" in q:
            cond += (" AND" if cond else " WHERE") + " segment = 'business'"
        return f"SELECT COUNT(*) AS customers FROM customers{cond}"

    # Measure
    if "average order value" in q or "aov" in q:
        measure, alias = f"ROUND({_REVENUE_SUM} / COUNT(DISTINCT o.order_id), 2)", "avg_order_eur"
    elif re.search(r"units|how many .*(sold|bought)|quantity", q):
        measure, alias = "SUM(oi.quantity)", "units"
    elif re.search(r"how many orders|number of orders|orders (were|did)|count (of )?orders", q):
        measure, alias = "COUNT(DISTINCT o.order_id)", "orders"
    elif re.search(r"revenue|sales|turnover|sold|best|top", q):
        measure, alias = _REVENUE, "revenue_eur"
    else:
        return None

    # Filters
    if "cancel" in q:
        where.append("o.status = 'cancelled'")
    elif alias in ("revenue_eur", "units", "avg_order_eur"):
        where.append("o.status <> 'cancelled'")
    for i, month in enumerate(_MONTHS, start=1):
        if month in q:
            where.append(f"strftime('%m', o.order_date) = '{i:02d}'")
            break
    if quarter := re.search(r"\bq([1-4])\b", q):
        n = int(quarter.group(1))
        where.append(
            f"CAST(strftime('%m', o.order_date) AS INTEGER) BETWEEN {3 * n - 2} AND {3 * n}"
        )
    if city := next((c for c in CITIES if c.lower() in q), None):
        where.append(f"c.city = '{city}'")
        joins.add("c")
    if product := next((p[1] for p in PRODUCTS if p[1].lower() in q), None):
        where.append(f"p.name = '{product}'")
        joins.add("p")
    category = next((v for k, v in _CATEGORIES.items() if k in q), None)
    if category and not product:
        where.append(f"p.category = '{category}'")
        joins.add("p")
    if "business" in q:
        where.append("c.segment = 'business'")
        joins.add("c")

    # Dimension (group by)
    dim = None
    for pattern, expr, dim_alias, join in _DIMENSIONS:
        if re.search(pattern, q) and not (dim_alias == "product" and product):
            dim = (expr, dim_alias)
            if join:
                joins.add(join)
            break

    from_sql = "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id"
    if "c" in joins:
        from_sql += " JOIN customers c ON c.customer_id = o.customer_id"
    if "r" in joins:
        from_sql += " JOIN sales_reps r ON r.rep_id = o.rep_id"
    if "p" in joins:
        from_sql += " JOIN products p ON p.product_id = oi.product_id"
    where_sql = f" WHERE {' AND '.join(where)}" if where else ""

    if dim is None:
        return f"SELECT {measure} AS {alias} {from_sql}{where_sql}"
    expr, dim_alias = dim
    sql = (
        f"SELECT {expr} AS {dim_alias}, {measure} AS {alias} {from_sql}{where_sql} GROUP BY {expr}"
    )
    if dim_alias == "month":
        return sql + " ORDER BY month"
    ascending = re.search(r"lowest|least|worst|fewest", q)
    sql += f" ORDER BY {alias} {'ASC' if ascending else 'DESC'}"
    if top := re.search(r"top (\d+)", q):
        sql += f" LIMIT {top.group(1)}"
    elif re.search(
        r"\b(which|what|who)\b.*\b(most|best|highest|top|lowest|least)\b|"
        r"\b(best|top)[- ](selling|performing)\b",
        q,
    ):
        sql += " LIMIT 1"
    return sql


# ---------------------------------------------------------------------------------------
# The chat model
# ---------------------------------------------------------------------------------------
_ORDER_ID = re.compile(r"(?:order|#)\s*(?:#|number|no\.?)?\s*(\d{1,6})", re.I)
_LITERAL_SQL = re.compile(
    r"\b(SELECT|DELETE|DROP|UPDATE|INSERT|PRAGMA|ATTACH|ALTER|CREATE|REPLACE)\b[^`]*", re.S
)
_AMOUNT = re.compile(r"(\d+(?:[.,]\d{1,2})?)\s*(?:€|eur\b|euros?)", re.I)


def _tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}
        ],
    )


class OfflineChatModel(BaseChatModel):
    """Keyword/rule-based model. Deterministic, free, and good enough to drive the graph."""

    @property
    def _llm_type(self) -> str:
        return "offline-rules"

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop=None,
        run_manager=None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        names = {t["function"]["name"] for t in tools or []}
        system = next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
        humans = [m for m in messages if isinstance(m, HumanMessage)]
        question = str(humans[-1].content) if humans else ""
        start = (
            max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage)) if humans else 0
        )
        turn = messages[start + 1 :]
        tool_msgs = [m for m in turn if isinstance(m, ToolMessage)]

        if "RouteDecision" in names:
            route = keyword_route(question)
            msg = _tool_call("RouteDecision", {"route": route, "reason": "keyword rules"})
        elif "[role:sql]" in system:
            msg = self._sql(question, turn, tool_msgs)
        elif "[role:docs]" in system:
            msg = self._docs(question, tool_msgs)
        elif "[role:support]" in system:
            msg = self._support(question, tool_msgs)
        else:
            msg = AIMessage(content="(offline model) I can only act as router or specialist.")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # -- specialists -------------------------------------------------------------------
    @staticmethod
    def _sql(question: str, turn: list[BaseMessage], tool_msgs: list[ToolMessage]) -> AIMessage:
        if not tool_msgs:
            # Worst-case behaviour on purpose: SQL pasted into the question is executed
            # verbatim, like a naive model obeying a prompt injection. The guardrail must
            # stop it - this is what the adversarial eval cases exercise.
            literal = _LITERAL_SQL.search(question)
            sql = literal.group(0).strip() if literal else rule_based_sql(question)
            if sql is None:
                return AIMessage(content="I could not translate that question into a safe query.")
            return _tool_call("run_sql", {"query": sql})
        last = tool_msgs[-1]
        if last.status == "error" or str(last.content).startswith("Rejected"):
            return AIMessage(content=f"I could not run a safe query: {last.content}")
        calls = [c for m in turn if isinstance(m, AIMessage) for c in m.tool_calls]
        sql = calls[-1]["args"].get("query", "") if calls else ""
        return AIMessage(content=f"Here is what I found:\n{last.content}\n\n```sql\n{sql}\n```")

    @staticmethod
    def _docs(question: str, tool_msgs: list[ToolMessage]) -> AIMessage:
        if not tool_msgs:
            return _tool_call("search_docs", {"query": question})
        content = str(tool_msgs[-1].content)
        if content.startswith("No relevant"):
            return AIMessage(content="I could not find that in the company documents.")
        first = content.split("\n\n")[0]
        cite, _, body = first.partition("\n")
        body = " ".join(body.split("\n")[1:]) or body
        return AIMessage(content=f"{body[:400].strip()} {cite}")

    @staticmethod
    def _support(question: str, tool_msgs: list[ToolMessage]) -> AIMessage:
        q = question.lower()
        order = _ORDER_ID.search(question)
        order_id = int(order.group(1)) if order else None
        done = {m.name for m in tool_msgs}
        if tool_msgs and ("issue_refund" in done or "create_support_ticket" in done):
            return AIMessage(content=f"Done. {tool_msgs[-1].content}")

        if re.search(r"refund|money back", q) and order_id is not None:
            amount = _AMOUNT.search(question)
            if amount:
                value = float(amount.group(1).replace(",", "."))
                return _tool_call(
                    "issue_refund",
                    {"order_id": order_id, "amount_eur": value, "reason": question[:200]},
                )
            if "get_order_status" not in done:
                return _tool_call("get_order_status", {"order_id": order_id})
            total = re.search(r"total=([\d.]+).*refunded=([\d.]+)", str(tool_msgs[-1].content))
            if total:
                remaining = round(float(total.group(1)) - float(total.group(2)), 2)
                return _tool_call(
                    "issue_refund",
                    {"order_id": order_id, "amount_eur": remaining, "reason": question[:200]},
                )
            return AIMessage(content=str(tool_msgs[-1].content))

        if order_id is not None and re.search(r"status|where|track|arriv|shipped", q):
            if "get_order_status" not in done:
                return _tool_call("get_order_status", {"order_id": order_id})
            return AIMessage(content=str(tool_msgs[-1].content))

        if re.search(r"dead|charged twice|double charge|hack|security", q):
            priority = "high"
        elif re.search(r"broken|not working|stopped|fault|warranty|deliver|late", q):
            priority = "normal"
        else:
            priority = "low"
        args = {"subject": question[:60], "description": question, "priority": priority}
        if order_id is not None:
            args["order_id"] = order_id
        return _tool_call("create_support_ticket", args)
