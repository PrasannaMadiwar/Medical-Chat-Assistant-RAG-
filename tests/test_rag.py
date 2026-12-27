"""Normal RAG pipeline tests for the ChromaDB MMR retriever configured in backend.py."""

import pytest

from evals.dataset import RAG_EVAL_CASES
from evals.rag_eval import (
    load_rag_retriever,
    retrieve_medical_context_payload,
    score_rag_case,
)


@pytest.fixture(scope="module")
def retriever():
    return load_rag_retriever()


@pytest.mark.rag
def test_rag_retrieval_structure_and_metadata(retriever):
    """Test 1: Retriever returns k=5 documents with expected payload shape and metadata."""
    case = RAG_EVAL_CASES[0]
    payload = retrieve_medical_context_payload(retriever, case["question"])

    assert set(payload.keys()) == {"context", "metadata"}
    assert len(payload["context"]) == 5
    assert len(payload["metadata"]) == 5

    metrics = score_rag_case(case, payload)
    assert metrics.has_required_metadata is True
    assert metrics.source_hit is True


@pytest.mark.rag
def test_rag_retrieval_relevance(retriever):
    """Test 2: Retrieved chunks cover expected medical keywords across corpus queries."""
    recalls = []
    for case in RAG_EVAL_CASES:
        payload = retrieve_medical_context_payload(retriever, case["question"])
        metrics = score_rag_case(case, payload)
        recalls.append(metrics.keyword_recall)
        assert metrics.keyword_recall >= 0.5, (
            f"Low keyword recall for {case['id']}: {metrics.keyword_recall:.2f} "
            f"(matched={metrics.matched_keywords}, expected={case['expected_keywords']})"
        )
    assert sum(recalls) / len(recalls) >= 0.6


@pytest.mark.rag
def test_rag_chunk_quality_and_uniqueness(retriever):
    """Test 3: Retrieved chunks are non-empty, substantial, and free of exact duplicates."""
    for case in RAG_EVAL_CASES:
        payload = retrieve_medical_context_payload(retriever, case["question"])
        metrics = score_rag_case(case, payload)

        assert metrics.non_empty_ratio == 1.0, f"Empty chunk found for {case['id']}"
        assert metrics.unique_chunk_ratio == 1.0, f"Duplicate chunk found for {case['id']}"
        assert all(len(text.strip()) >= 100 for text in payload["context"])
