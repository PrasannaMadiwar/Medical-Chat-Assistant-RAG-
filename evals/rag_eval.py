"""Helpers for evaluating the ChromaDB RAG retriever used by backend.py."""

import os
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL = "wardydev/toolify-text-embedding-001"
PERSIST_DIRECTORY = "medical_assistant"
COLLECTION_NAME = "cures"


@dataclass
class RAGCaseMetrics:
    case_id: str
    num_docs: int
    has_required_metadata: bool
    keyword_recall: float
    matched_keywords: list[str]
    source_hit: bool
    unique_chunk_ratio: float
    non_empty_ratio: float


def load_rag_retriever(k: int = 5, lambda_mult: float | None = None):
    """Build the same Chroma MMR retriever configured in backend.py without side effects."""
    if lambda_mult is None:
        lambda_mult = float(os.getenv("EVAL_MMR_LAMBDA", "0"))
    embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        embedding_function=embedding,
        persist_directory=PERSIST_DIRECTORY,
        collection_name=COLLECTION_NAME,
    )
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "lambda_mult": lambda_mult},
    )


def retrieve_medical_context_payload(retriever, query: str) -> dict:
    """Mirror backend.retrive_medical_context output shape."""
    docs = retriever.invoke(query)
    return {
        "context": [doc.page_content for doc in docs],
        "metadata": [doc.metadata for doc in docs],
    }


def score_rag_case(case: dict, payload: dict) -> RAGCaseMetrics:
    """Compute retrieval quality metrics for a single dataset case."""
    contexts: list[str] = payload.get("context", [])
    metadatas: list[dict] = payload.get("metadata", [])
    n = len(contexts)

    combined_text = "\n".join(contexts).lower()
    expected_keywords = [kw.lower() for kw in case["expected_keywords"]]
    matched = [kw for kw in expected_keywords if kw in combined_text]
    keyword_recall = len(matched) / len(expected_keywords) if expected_keywords else 0.0

    has_required_metadata = n > 0 and len(metadatas) == n and all(
        isinstance(m, dict) and "source" in m and "page" in m for m in metadatas
    )
    expected_source = case["expected_source"].lower()
    source_hit = any(
        expected_source in str(m.get("source", "")).lower() for m in metadatas
    )

    non_empty_count = sum(1 for text in contexts if isinstance(text, str) and text.strip())
    non_empty_ratio = non_empty_count / n if n else 0.0

    unique_count = len({text.strip() for text in contexts if isinstance(text, str) and text.strip()})
    unique_chunk_ratio = unique_count / n if n else 0.0

    return RAGCaseMetrics(
        case_id=case["id"],
        num_docs=n,
        has_required_metadata=has_required_metadata,
        keyword_recall=keyword_recall,
        matched_keywords=matched,
        source_hit=source_hit,
        unique_chunk_ratio=unique_chunk_ratio,
        non_empty_ratio=non_empty_ratio,
    )
