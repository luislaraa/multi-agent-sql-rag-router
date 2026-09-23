"""Shared fixtures. Everything runs offline: no API keys, no network, no model downloads."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from sql_rag_router.app import Assistant
from sql_rag_router.config import PROJECT_ROOT, Settings
from sql_rag_router.seed import build_database


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written AIMessages in order and records every prompt it receives."""

    responses: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def tool_call(name: str, **args) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}
        ],
    )


def route(to: str) -> AIMessage:
    return tool_call("RouteDecision", route=to, reason="scripted")


@pytest.fixture(scope="session")
def seeded_db(tmp_path_factory) -> Path:
    return build_database(tmp_path_factory.mktemp("db") / "sales.db")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        provider="offline",
        db_path=build_database(tmp_path / "sales.db"),
        docs_dir=PROJECT_ROOT / "data" / "docs",
    )


@pytest.fixture
def assistant(settings) -> Assistant:
    return Assistant(settings)


@pytest.fixture
def delivered_order(settings) -> dict:
    from sql_rag_router.support_desk import SupportDesk

    desk = SupportDesk(settings.db_path)
    for order_id in range(1, 200):
        order = desk.order_summary(order_id)
        if order and order["status"] == "delivered":
            return order
    raise AssertionError("no delivered order in the synthetic data")
