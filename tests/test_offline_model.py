import pytest

from sql_rag_router.graph import RouteDecision
from sql_rag_router.offline_model import OfflineChatModel, keyword_route, rule_based_sql
from sql_rag_router.sql_guard import validate_sql


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What was total revenue in March?", "sql"),
        ("Top 5 products by units sold", "sql"),
        ("What is the warranty on laptops?", "docs"),
        ("Do you ship to Portugal?", "docs"),
        ("I want a refund for order 12", "support"),
        ("I forgot my password", "support"),
        ("hello", "support"),
    ],
)
def test_keyword_route(text, expected):
    assert keyword_route(text) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What was total revenue per month?",
        "Which sales rep had the highest revenue in Madrid?",
        "How many units of the Nimbus Earbuds were sold in Q2?",
        "How many customers are in Sevilla?",
        "Average order value for business customers",
    ],
)
def test_rule_based_sql_produces_valid_queries(question):
    sql = rule_based_sql(question)
    assert sql is not None
    assert validate_sql(sql).ok


def test_structured_output_protocol():
    router = OfflineChatModel().with_structured_output(RouteDecision)
    decision = router.invoke("How many orders were cancelled?")
    assert isinstance(decision, RouteDecision)
    assert decision.route == "sql"
