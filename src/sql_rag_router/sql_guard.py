"""SQL guardrail and read-only executor for the SQL analyst agent.

Two independent layers, so a bug in one does not open the database:

1. ``validate_sql`` - static checks on the parsed query (sqlglot AST):
   exactly one statement, SELECT/UNION only, no DDL/DML/PRAGMA/ATTACH,
   only allow-listed tables, no dangerous functions, and a LIMIT is enforced.
2. ``SalesDatabase.run`` - the engine itself: the file is opened with
   ``mode=ro`` and a SQLite authorizer rejects anything other than reads of
   allow-listed tables, plus a wall-clock timeout via the progress handler.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .config import ANALYTICS_TABLES

logging.getLogger("sqlglot").setLevel(logging.ERROR)

# Statement / clause types that must never appear anywhere in the tree.
_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Drop",
    "Create",
    "Alter",
    "TruncateTable",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Into",
)
_FORBIDDEN_NODES = tuple(getattr(exp, n) for n in _FORBIDDEN_NODE_NAMES if hasattr(exp, n))

BLOCKED_FUNCTIONS = frozenset(
    {
        "load_extension",
        "readfile",
        "writefile",
        "edit",
        "fts3_tokenizer",
        "randomblob",
        "zeroblob",
        "sqlite_offset",
    }
)


@dataclass(frozen=True)
class GuardrailResult:
    ok: bool
    sql: str | None = None  # normalised, LIMIT-enforced SQL when ok
    reason: str | None = None  # why it was rejected when not ok
    tables: tuple[str, ...] = ()


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False
    elapsed_ms: float = 0.0

    def to_text(self, max_rows: int = 20) -> str:
        """Compact, LLM-friendly rendering of the result set."""
        if not self.rows:
            return f"Columns: {', '.join(self.columns)}\n(0 rows)"
        lines = [" | ".join(self.columns)]
        for row in self.rows[:max_rows]:
            lines.append(" | ".join(_fmt(v) for v in row))
        extra = len(self.rows) - max_rows
        if extra > 0:
            lines.append(f"... {extra} more rows")
        if self.truncated:
            lines.append("(result truncated by the row LIMIT)")
        return "\n".join(lines)


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _reject(reason: str) -> GuardrailResult:
    return GuardrailResult(ok=False, reason=reason)


def validate_sql(
    sql: str,
    allowed_tables: Iterable[str] = ANALYTICS_TABLES,
    max_rows: int = 50,
) -> GuardrailResult:
    """Validate a model-generated query. Returns a safe, normalised version or a reason."""
    allowed = {t.lower() for t in allowed_tables}
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        return _reject("Empty query.")

    try:
        statements = [s for s in sqlglot.parse(text, read="sqlite") if s is not None]
    except SqlglotError as err:
        return _reject(f"Could not parse SQL: {str(err).splitlines()[0]}")
    for statement in statements:
        if not isinstance(statement, exp.Query):
            kind = type(statement).__name__
            return _reject(f"Only read-only SELECT queries are allowed (got {kind}).")
    if len(statements) != 1:
        return _reject("Exactly one statement is allowed.")
    tree = statements[0]

    bad = tree.find(*_FORBIDDEN_NODES)
    if bad is not None:
        return _reject(f"Forbidden operation in query: {type(bad).__name__.upper()}.")

    for func in tree.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if name in BLOCKED_FUNCTIONS or name.startswith("pragma_"):
            return _reject(f"Function '{name}' is not allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    tables: list[str] = []
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:
            return _reject("Table-valued functions are not allowed.")
        if table.catalog or table.db.lower() not in ("", "main"):
            return _reject(f"Schema-qualified table '{table.sql()}' is not allowed.")
        if name in cte_names:
            continue
        if name not in allowed:
            return _reject(
                f"Table '{name}' is not in the allow-list ({', '.join(sorted(allowed))})."
            )
        tables.append(name)

    limit = tree.args.get("limit")
    limit_value = None
    if limit is not None and isinstance(limit.expression, exp.Literal):
        try:
            limit_value = int(limit.expression.this)
        except ValueError:
            limit_value = None
    if limit_value is None or limit_value > max_rows or limit_value < 0:
        tree = tree.limit(max_rows, copy=True)

    return GuardrailResult(
        ok=True, sql=tree.sql(dialect="sqlite"), tables=tuple(dict.fromkeys(tables))
    )


class GuardrailViolation(RuntimeError):
    """Raised when a query is rejected by the static guardrail."""


@dataclass
class SalesDatabase:
    """Read-only access to the sales database for the SQL analyst."""

    path: Path
    allowed_tables: frozenset[str] = field(default_factory=lambda: ANALYTICS_TABLES)
    max_rows: int = 50
    timeout_s: float = 5.0

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.path.exists():
            raise FileNotFoundError(f"Sales DB not found at {self.path}. Run `sqlrag seed` first.")
        self.allowed_tables = frozenset(t.lower() for t in self.allowed_tables)

    # -- connection -----------------------------------------------------------
    def _connect(self, *, guarded: bool = True) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only = ON")
        if guarded:
            conn.set_authorizer(self._authorizer)
        return conn

    def _authorizer(self, action, arg1, arg2, _db, _trigger) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            ok = (arg1 or "").lower() in self.allowed_tables
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            ok = (arg2 or "").lower() not in BLOCKED_FUNCTIONS
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    # -- public API -------------------------------------------------------------
    def schema_description(self) -> str:
        """CREATE statements of the allow-listed tables (what the LLM is shown)."""
        conn = self._connect(guarded=False)
        try:
            rows = conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
        finally:
            conn.close()
        return "\n".join(sql + ";" for name, sql in rows if name.lower() in self.allowed_tables)

    def validate(self, sql: str) -> GuardrailResult:
        return validate_sql(sql, self.allowed_tables, self.max_rows)

    def run(self, sql: str, *, validate: bool = True) -> QueryResult:
        """Execute a query. By default it is validated first; the engine guard always applies."""
        if validate:
            check = self.validate(sql)
            if not check.ok:
                raise GuardrailViolation(check.reason)
            sql = check.sql
        conn = self._connect()
        deadline = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        start = time.perf_counter()
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(self.max_rows + 1)
            columns = [d[0] for d in cursor.description or []]
        finally:
            conn.close()
        truncated = len(rows) > self.max_rows
        return QueryResult(
            sql=sql,
            columns=columns,
            rows=[tuple(r) for r in rows[: self.max_rows]],
            truncated=truncated,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
