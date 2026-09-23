"""Pluggable chat-model factory: Gemini (default), Claude via the Anthropic API, or offline."""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

from .config import Settings

PROVIDERS = ("gemini", "anthropic", "offline")


class MissingCredentialsError(RuntimeError):
    pass


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.provider
    extra = {} if settings.temperature is None else {"temperature": settings.temperature}

    if provider == "offline":
        from .offline_model import OfflineChatModel

        return OfflineChatModel()

    if provider == "gemini":
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise MissingCredentialsError(
                "Set GOOGLE_API_KEY (see .env.example) or use --provider offline."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.gemini_model, max_retries=2, **extra)

    if provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise MissingCredentialsError(
                "Set ANTHROPIC_API_KEY (see .env.example) or use --provider offline."
            )
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as err:  # pragma: no cover - optional extra
            raise ImportError('Install the optional extra: pip install -e ".[anthropic]"') from err

        return ChatAnthropic(
            model=settings.anthropic_model, max_tokens=2048, max_retries=2, **extra
        )

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Choose one of {PROVIDERS}.")
