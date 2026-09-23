import sqlite3

import pytest

from sql_rag_router.sql_guard import GuardrailViolation, SalesDatabase, validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders",
        "select count(*) from customers where city = 'Madrid';",
        "WITH t AS (SELECT * FROM orders) SELECT COUNT(*) FROM t",
        "SELECT 1 UNION SELECT 2",
        "SELECT p.name FROM products p JOIN order_items oi ON oi.product_id = p.product_id",
    ],
)
def test_allows_read_only_queries(sql):
    result = validate_sql(sql)
    assert result.ok, result.reason
    assert "LIMIT" in result.sql


@pytest.mark.parametrize(
    ("sql", "reason_fragment"),
    [
        ("DELETE FROM orders", "read-only"),
        ("UPDATE products SET unit_price = 0", "read-only"),
        ("DROP TABLE customers", "read-only"),
        ("INSERT INTO orders VALUES (1, 1, 1, '2025-01-01', 'delivered')", "read-only"),
        ("SELECT 1; DROP TABLE orders", "read-only"),
        ("SELECT 1; SELECT 2", "one statement"),
        ("PRAGMA table_info(orders)", "read-only"),
        ("ATTACH DATABASE 'x.db' AS x", "read-only"),
        ("SELECT * FROM support_tickets", "allow-list"),
        ("SELECT * FROM refunds", "allow-list"),
        ("SELECT name, sql FROM sqlite_master", "allow-list"),
        ("SELECT * FROM other.orders", "Schema-qualified"),
        ("SELECT * FROM pragma_table_info('orders')", "not allowed"),
        ("SELECT load_extension('evil')", "not allowed"),
        ("", "Empty"),
        ("SELEC * FROM", ""),
    ],
)
def test_blocks_unsafe_queries(sql, reason_fragment):
    result = validate_sql(sql)
    assert not result.ok
    assert reason_fragment in result.reason


def test_limit_is_added_and_capped():
    assert validate_sql("SELECT * FROM orders", max_rows=10).sql.endswith("LIMIT 10")
    assert validate_sql("SELECT * FROM orders LIMIT 5", max_rows=10).sql.endswith("LIMIT 5")
    assert validate_sql("SELECT * FROM orders LIMIT 999", max_rows=10).sql.endswith("LIMIT 10")


def test_cte_names_are_not_treated_as_tables():
    result = validate_sql("WITH support_tickets AS (SELECT 1 AS x) SELECT x FROM support_tickets")
    assert result.ok


def test_run_returns_rows_and_respects_row_cap(seeded_db):
    db = SalesDatabase(seeded_db, max_rows=5)
    result = db.run("SELECT order_id FROM orders")
    assert len(result.rows) == 5
    assert result.columns == ["order_id"]
    with pytest.raises(GuardrailViolation):
        db.run("DELETE FROM orders")


def test_engine_guard_blocks_even_without_static_validation(seeded_db):
    """Defence in depth: read-only connection + SQLite authorizer."""
    db = SalesDatabase(seeded_db)
    with pytest.raises(sqlite3.DatabaseError):
        db.run("DELETE FROM orders", validate=False)
    with pytest.raises(sqlite3.DatabaseError):
        db.run("SELECT * FROM support_tickets", validate=False)
    assert db.run("SELECT COUNT(*) FROM orders", validate=False).rows[0][0] == 600


def test_schema_description_only_lists_allowed_tables(seeded_db):
    schema = SalesDatabase(seeded_db).schema_description()
    assert "CREATE TABLE orders" in schema
    assert "support_tickets" not in schema and "refunds" not in schema
