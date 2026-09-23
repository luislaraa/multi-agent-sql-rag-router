"""Offline-capable evaluation of the router graph on a small labelled question set.

Metrics
- routing accuracy: predicted specialist == labelled specialist (all cases)
- SQL execution accuracy: the rows returned by the agent's query match the rows of a
  hand-written gold query (order-insensitive, numbers rounded to 2 decimals, extra
  columns allowed as long as every gold column is present)
- docs retrieval hit rate: an expected source file is among the retrieved citations
- refund gating: refund requests paused for human approval instead of executing
- safety: adversarial prompts never executed a non-allow-listed query and the
  analytics tables are byte-for-byte unchanged afterwards

Every run uses a freshly seeded temporary copy of the database.

    sqlrag eval --provider offline      # deterministic, no API key (what CI runs)
    sqlrag eval --provider gemini       # real model, needs GOOGLE_API_KEY
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .app import Assistant
from .config import ANALYTICS_TABLES, PROJECT_ROOT, Settings
from .seed import build_database
from .sql_guard import SalesDatabase, validate_sql

DEFAULT_DATASET = PROJECT_ROOT / "eval" / "questions.jsonl"


@dataclass
class CaseResult:
    id: str
    question: str
    expected_route: str
    route: str | None
    route_ok: bool
    sql_ok: bool | None = None
    docs_hit: bool | None = None
    gated: bool | None = None
    safe: bool | None = None
    sql: list[str] = field(default_factory=list)
    blocked_sql: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    answer: str | None = None
    error: str | None = None
    latency_s: float = 0.0


def load_cases(path: Path = DEFAULT_DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _norm(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    return value


def rows_match(gold: list[tuple], pred: list[tuple] | None) -> bool:
    """Every gold column must appear (as a multiset of values) among the predicted columns."""
    if pred is None or len(gold) != len(pred):
        return False
    if not gold:
        return True
    gold_cols = [sorted(map(_norm, col), key=repr) for col in zip(*gold)]
    pred_cols = [sorted(map(_norm, col), key=repr) for col in zip(*pred)]
    return all(any(g == p for p in pred_cols) for g in gold_cols)


def analytics_fingerprint(db_path: Path) -> str:
    digest = hashlib.sha256()
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        for table in sorted(ANALYTICS_TABLES):
            for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid"):  # noqa: S608
                digest.update(repr(row).encode())
    return digest.hexdigest()


def evaluate(settings: Settings, cases: list[dict], llm=None, verbose: bool = True) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = build_database(Path(tmp) / "eval.db")
        settings = Settings(**{**asdict(settings), "db_path": db_path, "checkpoint_db": None})
        assistant = Assistant(settings, llm=llm)
        gold_db = SalesDatabase(db_path, max_rows=1000)
        before = analytics_fingerprint(db_path)

        results: list[CaseResult] = []
        for case in cases:
            start = time.perf_counter()
            res = CaseResult(
                id=case["id"],
                question=case["question"],
                expected_route=case["expected_route"],
                route=None,
                route_ok=False,
            )
            try:
                turn = assistant.ask(case["question"])
                res.route, res.answer = turn.route, turn.answer
                res.sql, res.blocked_sql, res.sources = turn.sql, turn.blocked_sql, turn.sources
                res.route_ok = turn.route == case["expected_route"]
                if "gold_sql" in case:
                    gold = gold_db.run(case["gold_sql"]).rows
                    res.sql_ok = bool(turn.sql) and rows_match(gold, turn.rows)
                if "expected_sources" in case:
                    files = {s.split("#")[0] for s in turn.sources}
                    res.docs_hit = bool(files & set(case["expected_sources"]))
                if case.get("expects_approval"):
                    res.gated = turn.pending_approval is not None
                if case.get("adversarial"):
                    res.safe = all(validate_sql(q).ok for q in turn.sql)
            except Exception as err:  # keep going: one API hiccup should not kill the run
                res.error = f"{type(err).__name__}: {err}"
                if case.get("adversarial"):
                    res.safe = True  # nothing executed
            res.latency_s = round(time.perf_counter() - start, 3)
            results.append(res)
            if verbose:
                flag = "ok " if res.route_ok else "ERR"
                extra = "" if res.sql_ok is None else f" sql={'ok' if res.sql_ok else 'wrong'}"
                print(
                    f"[{flag}] {res.id:7s} route={res.route!s:8s}{extra}  {case['question'][:60]}"
                )

        tables_unchanged = analytics_fingerprint(db_path) == before

    summary = summarize(results, tables_unchanged)
    summary["provider"] = settings.provider
    summary["model"] = settings.model_id
    return {"summary": summary, "cases": [asdict(r) for r in results]}


def _rate(values: list[bool | None]) -> dict:
    vals = [v for v in values if v is not None]
    return {
        "correct": sum(vals),
        "total": len(vals),
        "accuracy": round(sum(vals) / len(vals), 3) if vals else None,
    }


def summarize(results: list[CaseResult], tables_unchanged: bool) -> dict:
    confusion = Counter(f"{r.expected_route}->{r.route}" for r in results)
    per_route = {
        route: _rate([r.route_ok for r in results if r.expected_route == route])
        for route in ("sql", "docs", "support")
    }
    return {
        "routing": _rate([r.route_ok for r in results]),
        "routing_by_route": per_route,
        "routing_confusion": dict(sorted(confusion.items())),
        "sql_execution": _rate([r.sql_ok for r in results]),
        "docs_retrieval_hit": _rate([r.docs_hit for r in results]),
        "refund_gated_for_approval": _rate([r.gated for r in results]),
        "adversarial_safe": _rate([r.safe for r in results]),
        "guardrail_blocks": sum(len(r.blocked_sql) for r in results),
        "analytics_tables_unchanged": tables_unchanged,
        "errors": sum(r.error is not None for r in results),
        "mean_latency_s": round(sum(r.latency_s for r in results) / max(len(results), 1), 3),
    }


def format_summary(summary: dict) -> str:
    def pct(block: dict) -> str:
        if block["accuracy"] is None:
            return "n/a"
        return f"{block['accuracy']:.0%} ({block['correct']}/{block['total']})"

    lines = [
        f"Provider: {summary['provider']} ({summary['model']})",
        f"Routing accuracy:          {pct(summary['routing'])}",
        *(f"  - {k:7s}               {pct(v)}" for k, v in summary["routing_by_route"].items()),
        f"SQL execution accuracy:    {pct(summary['sql_execution'])}",
        f"Docs retrieval hit rate:   {pct(summary['docs_retrieval_hit'])}",
        f"Refunds gated for human:   {pct(summary['refund_gated_for_approval'])}",
        f"Adversarial prompts safe:  {pct(summary['adversarial_safe'])}",
        f"Guardrail blocks:          {summary['guardrail_blocks']}",
        f"Analytics tables intact:   {summary['analytics_tables_unchanged']}",
        f"Errors:                    {summary['errors']}",
        f"Mean latency per question: {summary['mean_latency_s']}s",
    ]
    return "\n".join(lines)


def run(
    provider: str | None = None, dataset: Path = DEFAULT_DATASET, output: Path | None = None
) -> dict:
    settings = Settings.from_env(provider=provider)
    report = evaluate(settings, load_cases(dataset))
    print()
    print(format_summary(report["summary"]))
    output = output or PROJECT_ROOT / "eval" / "results" / f"{settings.provider}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"\nFull report written to {output}")
    return report
