"""Document retrieval for the RAG agent.

Documents are Markdown files split by ``##`` section, so every chunk carries a
citation like ``returns-and-refunds-policy.md#Return window``.

Two interchangeable LangChain retrievers:
- ``BM25Retriever`` (default): pure-Python Okapi BM25, no network, no model download.
  Ideal for a small, keyword-rich corpus and for offline CI.
- Chroma + Gemini embeddings (``RETRIEVER=chroma``, optional extra) for semantic search.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "the",
        "this",
        "to",
        "what",
        "when",
        "which",
        "with",
        "you",
        "your",
        "we",
        "can't",
        "cannot",
        "there",
        "their",
        "than",
    ]
)
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    """Tiny plural stripper ("costs" -> "cost", "batteries" -> "battery")."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def load_markdown_chunks(docs_dir: str | Path) -> list[Document]:
    """Split each Markdown file into one chunk per ``##`` section."""
    chunks: list[Document] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"^# (.+)$", text, flags=re.M)
        title = title_match.group(1).strip() if title_match else path.stem
        for section in re.split(r"^## ", text, flags=re.M)[1:]:
            heading, _, body = section.partition("\n")
            body = body.strip()
            if not body:
                continue
            chunks.append(
                Document(
                    page_content=f"{heading.strip()}\n{body}",
                    metadata={"source": path.name, "section": heading.strip(), "title": title},
                )
            )
    if not chunks:
        raise ValueError(f"No Markdown sections found in {docs_dir}")
    return chunks


def citation(doc: Document) -> str:
    return f"{doc.metadata.get('source')}#{doc.metadata.get('section')}"


class BM25Retriever(BaseRetriever):
    """Minimal fielded Okapi BM25 over in-memory LangChain Documents.

    The section text is scored with BM25; the document title adds a down-weighted
    bonus (``title_weight``) so "Aurora X1 battery" finds the right product sheet
    without every section of that sheet outranking the one that mentions the battery."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    docs: list[Document]
    k: int = 3
    k1: float = 1.5
    b: float = 0.75
    title_weight: float = 0.5
    min_score: float = Field(default=0.0, description="Drop hits scoring at or below this.")

    _tfs: list[Counter] = PrivateAttr(default_factory=list)
    _titles: list[set[str]] = PrivateAttr(default_factory=list)
    _idf: dict[str, float] = PrivateAttr(default_factory=dict)
    _avgdl: float = PrivateAttr(default=0.0)

    def model_post_init(self, __context) -> None:
        tokenized = [tokenize(d.page_content) for d in self.docs]
        self._tfs = [Counter(toks) for toks in tokenized]
        self._avgdl = sum(len(t) for t in tokenized) / max(len(tokenized), 1)
        n = len(tokenized)
        df = Counter(term for toks in tokenized for term in set(toks))
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._titles = [set(tokenize(d.metadata.get("title", ""))) for d in self.docs]

    def score(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores = []
        for tf, title in zip(self._tfs, self._titles):
            dl = sum(tf.values())
            s = self.title_weight * sum(self._idf.get(t, 1.0) for t in set(terms) & title)
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                    s += self._idf.get(term, 0.0) * f * (self.k1 + 1) / norm
            scores.append(s)
        return scores

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scored = sorted(zip(self.score(query), range(len(self.docs))), reverse=True)
        hits = []
        for s, i in scored[: self.k]:
            if s <= self.min_score:
                break
            hits.append(
                self.docs[i].model_copy(
                    update={"metadata": {**self.docs[i].metadata, "score": round(s, 3)}}
                )
            )
        return hits


def build_retriever(
    docs_dir: str | Path, kind: str = "bm25", k: int = 3, embedding_model: str | None = None
) -> BaseRetriever:
    chunks = load_markdown_chunks(docs_dir)
    if kind == "bm25":
        return BM25Retriever(docs=chunks, k=k)
    if kind == "chroma":
        return build_chroma_retriever(chunks, k=k, embedding_model=embedding_model)
    raise ValueError(f"Unknown retriever '{kind}' (expected 'bm25' or 'chroma').")


def build_chroma_retriever(
    chunks: list[Document], k: int = 3, embedding_model: str | None = None, embeddings=None
) -> BaseRetriever:
    """Semantic retriever: in-memory Chroma collection + Gemini embeddings (optional extra)."""
    try:
        from langchain_chroma import Chroma
    except ImportError as err:  # pragma: no cover - depends on optional extra
        raise ImportError('Install the optional extra: pip install -e ".[chroma]"') from err
    if embeddings is None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model or "gemini-embedding-001")
    store = Chroma.from_documents(chunks, embedding=embeddings, collection_name="company_docs")
    return store.as_retriever(search_kwargs={"k": k})
