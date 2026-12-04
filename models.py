"""Shared singletons for embeddings, reranker, and ChromaDB persistence."""

import os
from functools import lru_cache

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the bi-encoder embedding model once and reuse across ingestion and retrieval."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load the CrossEncoder reranker once and reuse across retrieval and local evals."""
    return CrossEncoder(RERANKER_MODEL_NAME)


@lru_cache(maxsize=1)
def get_chroma_client(persist_directory: str = CHROMA_DIR) -> chromadb.PersistentClient:
    """Return a shared persistent Chroma client."""
    os.makedirs(persist_directory, exist_ok=True)
    return chromadb.PersistentClient(path=persist_directory)
