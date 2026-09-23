"""High-level facade used by the CLI, the evaluation script and the tests."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .config import Settings
from .graph import Components, build_graph, current_turn
from .llm import build_chat_model
from .retrieval import build_retriever
from .seed import build_database
from .sql_guard import SalesDatabase
from .support_desk import SupportDesk


@dataclass
class TurnResult:
    """What happened in one user turn."""

    answer: str | None
    route: str | None
    route_reason: str | None
    pending_approval: dict | None = None  # set when the graph is paused for a human
    sql: list[str] = field(default_factory=list)  # queries executed this turn
    blocked_sql: list[str] = field(default_factory=list)  # queries rejected by the guardrail
    rows: list[tuple] | None = None  # rows of the last successful query
    sources: list[str] = field(default_factory=list)  # document citations retrieved
    tools: list[str] = field(default_factory=list)  # tool names called this turn


def build_checkpointer(settings: Settings):
    if settings.checkpoint_db is None:
        return InMemorySaver()
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as err:  # pragma: no cover - optional extra
        raise ImportError('CHECKPOINT_DB needs: pip install -e ".[persist]"') from err
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(settings.checkpoint_db, check_same_thread=False))


class Assistant:
    def __init__(
        self, settings: Settings | None = None, llm: BaseChatModel | None = None, checkpointer=None
    ) -> None:
        self.settings = settings or Settings.from_env()
        if not self.settings.db_path.exists():
            build_database(self.settings.db_path)
        self.llm = llm or build_chat_model(self.settings)
        self.db = SalesDatabase(self.settings.db_path, max_rows=self.settings.sql_max_rows)
        self.components = Components(
            llm=self.llm,
            db=self.db,
            retriever=build_retriever(
                self.settings.docs_dir,
                self.settings.retriever,
                embedding_model=self.settings.embedding_model,
            ),
            desk=SupportDesk(self.settings.db_path),
            max_tool_rounds=self.settings.max_tool_rounds,
        )
        self.graph = build_graph(self.components, checkpointer or build_checkpointer(self.settings))

    @staticmethod
    def new_thread() -> str:
        return uuid.uuid4().hex[:8]

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

    def ask(self, question: str, thread_id: str | None = None) -> TurnResult:
        thread_id = thread_id or self.new_thread()
        self.graph.invoke({"messages": [HumanMessage(question)]}, self._config(thread_id))
        return self.result(thread_id)

    def resume(self, thread_id: str, decision: Any) -> TurnResult:
        """Answer a pending human-approval interrupt, e.g. {"approved": True, "reviewer": "Ana"}."""
        self.graph.invoke(Command(resume=decision), self._config(thread_id))
        return self.result(thread_id)

    def result(self, thread_id: str) -> TurnResult:
        snapshot = self.graph.get_state(self._config(thread_id))
        values = snapshot.values
        turn = current_turn(values.get("messages", []))
        res = TurnResult(
            answer=None, route=values.get("route"), route_reason=values.get("route_reason")
        )
        if snapshot.interrupts:
            res.pending_approval = snapshot.interrupts[0].value
        for msg in turn:
            if isinstance(msg, AIMessage):
                res.tools += [c["name"] for c in msg.tool_calls]
                if not msg.tool_calls and msg.text:
                    res.answer = msg.text
            elif isinstance(msg, ToolMessage) and isinstance(msg.artifact, dict):
                art = msg.artifact
                if art.get("blocked"):
                    res.blocked_sql.append(art.get("sql", ""))
                elif "rows" in art:
                    res.sql.append(art["sql"])
                    res.rows = [tuple(r) for r in art["rows"]]  # checkpoints store lists
                res.sources += art.get("sources", [])
        return res

    def history(self, thread_id: str) -> list:
        return self.graph.get_state(self._config(thread_id)).values.get("messages", [])

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
