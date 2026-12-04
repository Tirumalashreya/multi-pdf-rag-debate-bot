"""Hybrid retrieval (Dense Vector Search + BM25 + RRF) with CrossEncoder reranking."""

import logging
import re

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from models import CHROMA_DIR, get_chroma_client, get_embeddings, get_reranker

logger = logging.getLogger(__name__)

_SYNONYMS = {
    "contradiction": "conflicting inconsistent discrepancy negation",
    "clinical": "medical biomedical healthcare patient",
    "neural": "deep learning transformer network",
    "dataset": "corpus benchmark data",
    "method": "approach framework model architecture",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def expand_query(query: str) -> str:
    """Append lightweight domain synonyms for recall without distorting CrossEncoder scoring."""
    tokens = set(_tokenize(query))
    extras = [syn for term, syn in _SYNONYMS.items() if term in tokens]
    return f"{query} {' '.join(extras)}".strip() if extras else query


def get_db(name: str) -> Chroma:
    """Return a LangChain Chroma handle backed by the shared persistent client."""
    return Chroma(
        collection_name=name,
        embedding_function=get_embeddings(),
        client=get_chroma_client(CHROMA_DIR),
    )


def _bm25_search(db: Chroma, query: str, k: int) -> list[Document]:
    """Run sparse BM25 keyword retrieval over documents stored in the Chroma collection."""
    raw = db.get(include=["documents", "metadatas"])
    texts = raw.get("documents") or []
    metas = raw.get("metadatas") or [{} for _ in texts]
    if not texts:
        return []

    tokenized_corpus = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query))
    top_indices = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        Document(page_content=texts[i], metadata=metas[i] or {})
        for i in top_indices
        if scores[i] > 0
    ]


def reciprocal_rank_fusion(
    dense_docs: list[Document],
    sparse_docs: list[Document],
    rrf_k: int = 60,
    limit: int = 14,
) -> list[Document]:
    """Merge dense and sparse rankings via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    def _doc_key(d: Document) -> str:
        return f"{d.metadata.get('page', '?')}:{d.metadata.get('chunk_id', '?')}:{d.page_content[:60]}"

    for rank, doc in enumerate(dense_docs, start=1):
        key = _doc_key(doc)
        doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(sparse_docs, start=1):
        key = _doc_key(doc)
        doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [doc_map[key] for key, _ in ordered[:limit]]


def retrieve_with_scores(query: str, collection_name: str, k: int = 10, top_n: int = 5) -> list[tuple[Document, float]]:
    """Run hybrid retrieval (Dense + BM25 + RRF) followed by CrossEncoder reranking."""
    db = get_db(collection_name)
    expanded = expand_query(query)

    dense_docs = db.similarity_search(expanded, k=k)
    sparse_docs = _bm25_search(db, expanded, k=k)
    candidates = reciprocal_rank_fusion(dense_docs, sparse_docs, limit=max(k, top_n * 2))
    if not candidates:
        return []

    pairs = [(query, d.page_content) for d in candidates]
    scores = get_reranker().predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

    return [(doc, float(score)) for doc, score in ranked[:top_n]]


def retrieve(query: str, collection_name: str, k: int = 10, top_n: int = 5) -> list[Document]:
    """Return only the top_n reranked Documents (backwards-compatible wrapper)."""
    return [doc for doc, _ in retrieve_with_scores(query, collection_name, k=k, top_n=top_n)]
