"""Layout-aware, hash-cached PDF ingestion into ChromaDB."""

import hashlib
import logging
import re
from typing import Any

import pymupdf
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import CHROMA_DIR, get_chroma_client, get_embeddings

logger = logging.getLogger(__name__)

SECTION_PATTERN = re.compile(
    r"^(?:\d+\.?\s+)?"
    r"(abstract|background|introduction|related work|methodology|methods|"
    r"experimental setup|experiments|results|discussion|conclusion|references)\b",
    re.IGNORECASE,
)


def compute_pdf_hash(pdf_path: str) -> str:
    """Return a short SHA-256 content hash so identical PDFs map to one persistent collection."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def collection_name_for_pdf(pdf_path: str, prefix: str = "paper") -> str:
    """Generate a deterministic, collision-free Chroma collection name for a PDF."""
    return f"{prefix}_{compute_pdf_hash(pdf_path)}"


def _extract_pages_with_pymupdf(pdf_path: str) -> tuple[list[Document], list[str]]:
    """Extract reading-order text per page using PyMuPDF and flag potential scanned pages."""
    docs: list[Document] = []
    warnings: list[str] = []
    low_text_pages = 0

    with pymupdf.open(pdf_path) as pdf:
        total_pages = len(pdf)
        for idx, page in enumerate(pdf, start=1):
            text = page.get_text("text", sort=True).strip()
            if len(text) < 50:
                low_text_pages += 1
            if text:
                docs.append(Document(page_content=text, metadata={"page": idx, "source": pdf_path}))

    if total_pages > 0 and low_text_pages > total_pages // 2:
        warnings.append(
            f"Warning: {low_text_pages}/{total_pages} pages in '{pdf_path}' had <50 chars "
            "(PDF may be scanned/image-based and need OCR)."
        )
    return docs, warnings


def _load_pdf_pages(pdf_path: str) -> tuple[list[Document], list[str]]:
    """Use layout-aware PyMuPDF extraction first, falling back to PyPDFLoader if needed."""
    try:
        docs, warnings = _extract_pages_with_pymupdf(pdf_path)
        if docs:
            return docs, warnings
    except Exception as exc:
        logger.warning("PyMuPDF extraction failed for %s (%s); falling back to PyPDFLoader.", pdf_path, exc)

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    for d in docs:
        d.metadata["page"] = int(d.metadata.get("page", 0)) + 1
    return docs, ["Used PyPDFLoader fallback."]


def _detect_section(text: str, current_section: str) -> str:
    """Update the active paper section if a line looks like a section heading."""
    for line in text.splitlines()[:6]:
        cleaned = line.strip().rstrip(".:")
        if len(cleaned) <= 60 and SECTION_PATTERN.match(cleaned):
            return cleaned.title()
    return current_section


def ingest_pdf(pdf_path: str, collection_name: str | None = None) -> dict[str, Any]:
    """Ingest a PDF into a persistent Chroma collection, skipping work if already cached."""
    col_name = collection_name or collection_name_for_pdf(pdf_path)
    client = get_chroma_client(CHROMA_DIR)

    try:
        existing = client.get_collection(col_name)
        count = existing.count()
        if count > 0:
            logger.info("Cache hit for collection '%s' (%d chunks).", col_name, count)
            return {"collection": col_name, "cached": True, "chunks": count, "warnings": []}
    except Exception:
        pass

    docs, warnings = _load_pdf_pages(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    current_section = "Body"
    for i, chunk in enumerate(chunks):
        current_section = _detect_section(chunk.page_content, current_section)
        chunk.metadata["chunk_id"] = i
        chunk.metadata["section"] = current_section

    if chunks:
        Chroma.from_documents(
            documents=chunks,
            embedding=get_embeddings(),
            collection_name=col_name,
            client=client,
        )

    logger.info("Ingested '%s' into '%s' (%d chunks).", pdf_path, col_name, len(chunks))
    return {"collection": col_name, "cached": False, "chunks": len(chunks), "warnings": warnings}
