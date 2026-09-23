import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from sql_rag_router.config import PROJECT_ROOT
from sql_rag_router.retrieval import (
    BM25Retriever,
    build_chroma_retriever,
    citation,
    load_markdown_chunks,
    tokenize,
)

DOCS = PROJECT_ROOT / "data" / "docs"


def test_chunks_carry_citations():
    chunks = load_markdown_chunks(DOCS)
    assert len(chunks) >= 20
    assert all(c.metadata["source"].endswith(".md") and c.metadata["section"] for c in chunks)
    assert all("Fictional" not in c.page_content for c in chunks)  # banner is not a section


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Return window?") == ["return", "window"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("return window business customers", "returns-and-refunds-policy.md#Return window"),
        ("express delivery cost", "shipping-policy.md#Shipping costs"),
        ("Aurora X1 battery hours", "product-aurora-x1-laptop.md#Specifications"),
        ("support opening hours Saturday", "support-handbook.md#Opening hours"),
    ],
)
def test_bm25_hit_at_3(query, expected):
    retriever = BM25Retriever(docs=load_markdown_chunks(DOCS), k=3)
    hits = retriever.invoke(query)
    assert expected in [citation(h) for h in hits]
    assert hits[0].metadata["source"] == expected.split("#")[0]  # right document on top
    assert hits[0].metadata["score"] >= hits[-1].metadata["score"] > 0


def test_bm25_returns_nothing_for_unrelated_query():
    retriever = BM25Retriever(docs=load_markdown_chunks(DOCS), k=3)
    assert retriever.invoke("zzzz qqqq") == []


def test_chroma_backend_with_fake_embeddings():
    pytest.importorskip("langchain_chroma")
    retriever = build_chroma_retriever(
        load_markdown_chunks(DOCS), k=2, embeddings=DeterministicFakeEmbedding(size=64)
    )
    assert len(retriever.invoke("warranty")) == 2
