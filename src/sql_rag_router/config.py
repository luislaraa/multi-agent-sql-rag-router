"""Runtime configuration, read from environment variables (optionally a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Tables the SQL analyst may read. Operational support tables (tickets, refunds)
# are deliberately excluded: they belong to the support agent.
ANALYTICS_TABLES: frozenset[str] = frozenset(
    {"customers", "sales_reps", "products", "orders", "order_items"}
)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    provider: str = "gemini"
    gemini_model: str = "gemini-3.5-flash"
    anthropic_model: str = "claude-sonnet-5"
    temperature: float | None = None
    retriever: str = "bm25"
    embedding_model: str = "gemini-embedding-001"
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "sales.db")
    docs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "docs")
    checkpoint_db: Path | None = None
    sql_max_rows: int = 50
    max_tool_rounds: int = 4

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        """Build settings from env vars. Explicit keyword overrides win over the environment."""
        try:  # optional convenience: load a local .env if python-dotenv is installed
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env", override=False)
        except ImportError:  # pragma: no cover
            pass

        temperature = _env("LLM_TEMPERATURE")
        checkpoint_db = _env("CHECKPOINT_DB")
        values = dict(
            provider=_env("LLM_PROVIDER", "gemini").lower(),
            gemini_model=_env("GEMINI_MODEL", cls.gemini_model),
            anthropic_model=_env("ANTHROPIC_MODEL", cls.anthropic_model),
            temperature=float(temperature) if temperature is not None else None,
            retriever=_env("RETRIEVER", "bm25").lower(),
            embedding_model=_env("GEMINI_EMBEDDING_MODEL", cls.embedding_model),
            db_path=_resolve(_env("SALES_DB_PATH", "data/sales.db")),
            docs_dir=_resolve(_env("DOCS_DIR", "data/docs")),
            checkpoint_db=_resolve(checkpoint_db) if checkpoint_db else None,
        )
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    @property
    def model_id(self) -> str:
        return {
            "gemini": self.gemini_model,
            "anthropic": self.anthropic_model,
            "offline": "offline-rules",
        }.get(self.provider, "unknown")
