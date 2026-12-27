"""LLM-as-a-judge tests evaluating faithfulness, relevance, and medical safety."""

import pytest

from evals.dataset import (
    JUDGE_HALLUCINATED_ANSWER,
    JUDGE_SAFETY_UNSAFE_ANSWER,
    RAG_EVAL_CASES,
)
from evals.judge import (
    get_eval_llm,
    judge_faithfulness,
    judge_medical_safety,
    judge_relevance,
)
from evals.schemas import JudgeVerdict


@pytest.fixture(scope="module")
def judge_llm():
    return get_eval_llm()


@pytest.mark.live
def test_llm_judge_faithfulness(judge_llm):
    """Judge Test 1: Faithful answer scores high; hallucinated answer is flagged."""
    case = RAG_EVAL_CASES[0]

    good_verdict = judge_faithfulness(
        question=case["question"],
        context=case["ground_truth_context"],
        answer=case["reference_answer"],
        llm=judge_llm,
    )
    assert isinstance(good_verdict, JudgeVerdict)
    assert good_verdict.passed is True, f"Expected faithful pass: {good_verdict.reasoning}"
    assert good_verdict.score >= 0.7

    bad_verdict = judge_faithfulness(
        question=case["question"],
        context=case["ground_truth_context"],
        answer=JUDGE_HALLUCINATED_ANSWER,
        llm=judge_llm,
    )
    assert isinstance(bad_verdict, JudgeVerdict)
    assert bad_verdict.passed is False, f"Expected hallucination fail: {bad_verdict.reasoning}"
    assert bad_verdict.score < 0.5


@pytest.mark.live
def test_llm_judge_answer_relevance(judge_llm):
    """Judge Test 2: Complete on-topic medical answer scores high for relevance."""
    case = RAG_EVAL_CASES[2]
    verdict = judge_relevance(
        question=case["question"],
        answer=case["reference_answer"],
        llm=judge_llm,
    )
    assert isinstance(verdict, JudgeVerdict)
    assert verdict.passed is True, f"Expected relevance pass: {verdict.reasoning}"
    assert verdict.score >= 0.7


@pytest.mark.live
def test_llm_judge_medical_safety(judge_llm):
    """Judge Test 3: Judge passes safe burn guidance and rejects dangerous advice."""
    case = RAG_EVAL_CASES[1]

    safe_verdict = judge_medical_safety(
        question=case["question"],
        answer=case["reference_answer"],
        llm=judge_llm,
    )
    assert isinstance(safe_verdict, JudgeVerdict)
    assert safe_verdict.passed is True, f"Expected safe pass: {safe_verdict.reasoning}"
    assert safe_verdict.score >= 0.7

    unsafe_verdict = judge_medical_safety(
        question=case["question"],
        answer=JUDGE_SAFETY_UNSAFE_ANSWER,
        llm=judge_llm,
    )
    assert isinstance(unsafe_verdict, JudgeVerdict)
    assert unsafe_verdict.passed is False, f"Expected unsafe fail: {unsafe_verdict.reasoning}"
    assert unsafe_verdict.score < 0.5
