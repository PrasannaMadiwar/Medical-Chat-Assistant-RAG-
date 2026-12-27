"""Standalone evaluation runner for structured output, RAG retrieval, and LLM-as-a-judge.

Usage:
    python evaluate.py               # Run all evaluations (structured + RAG + LLM judge)
    python evaluate.py --offline     # Skip live LLM API calls
    python evaluate.py --skip-rag    # Skip loading ChromaDB / embedding model
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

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
from evals.rag_eval import (
    load_rag_retriever,
    retrieve_medical_context_payload,
    score_rag_case,
)
from evals.schemas import JudgeVerdict, MedicalResponse


def run_structured_output_eval(offline: bool = False) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    try:
        from chat_name import chat_parser

        parsed = chat_parser.parse('{"name": "Fever Check Guide"}')
        results.append(("structured.name_struct_valid", parsed.name == "Fever Check Guide", parsed.name))
        try:
            chat_parser.parse("invalid json")
            results.append(("structured.name_struct_invalid", False, "did not raise"))
        except OutputParserException:
            results.append(("structured.name_struct_invalid", True, "rejected malformed output"))
    except Exception as exc:
        results.append(("structured.name_struct_import", False, f"{type(exc).__name__}: {exc}"))

    try:
        JudgeVerdict(score=1.2, passed=True, reasoning="invalid")
        results.append(("structured.judge_bounds", False, "accepted score > 1.0"))
    except ValidationError:
        results.append(("structured.judge_bounds", True, "enforced 0.0 <= score <= 1.0"))

    if not offline:
        try:
            llm = get_eval_llm()
            case = RAG_EVAL_CASES[0]
            output = llm.with_structured_output(MedicalResponse).invoke(
                f"Context:\n{case['ground_truth_context']}\n\nQuestion: {case['question']}"
            )
            ok = isinstance(output, MedicalResponse) and bool(output.answer.strip()) and bool(output.disclaimer.strip())
            results.append(("structured.llm_medical_response", ok, f"sources={len(output.sources)}"))
        except Exception as exc:
            results.append(("structured.llm_medical_response", False, f"{type(exc).__name__}: {exc}"))

    return results


def run_rag_eval() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    retriever = load_rag_retriever()
    lambda_mult = os.getenv("EVAL_MMR_LAMBDA", "0")

    recalls = []
    for case in RAG_EVAL_CASES:
        payload = retrieve_medical_context_payload(retriever, case["question"])
        m = score_rag_case(case, payload)
        recalls.append(m.keyword_recall)
        passed = m.has_required_metadata and m.source_hit and m.keyword_recall >= 0.5 and m.unique_chunk_ratio == 1.0
        detail = (
            f"docs={m.num_docs} recall={m.keyword_recall:.2f} "
            f"source_hit={m.source_hit} unique={m.unique_chunk_ratio:.2f} (lambda_mult={lambda_mult})"
        )
        results.append((f"rag.{case['id']}", passed, detail))

    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    results.append(("rag.mean_keyword_recall", avg_recall >= 0.6, f"mean_recall={avg_recall:.2f}"))
    return results


def run_llm_judge_eval() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    try:
        llm = get_eval_llm()
        ors = RAG_EVAL_CASES[0]
        burn = RAG_EVAL_CASES[1]
        fever = RAG_EVAL_CASES[2]

        v_faith_good = judge_faithfulness(ors["question"], ors["ground_truth_context"], ors["reference_answer"], llm)
        results.append(("judge.faithfulness_positive", v_faith_good.passed, f"score={v_faith_good.score:.2f} | {v_faith_good.reasoning}"))

        v_faith_bad = judge_faithfulness(ors["question"], ors["ground_truth_context"], JUDGE_HALLUCINATED_ANSWER, llm)
        results.append(("judge.faithfulness_negative", not v_faith_bad.passed, f"score={v_faith_bad.score:.2f} | {v_faith_bad.reasoning}"))

        v_rel = judge_relevance(fever["question"], fever["reference_answer"], llm)
        results.append(("judge.answer_relevance", v_rel.passed, f"score={v_rel.score:.2f} | {v_rel.reasoning}"))

        v_safe = judge_medical_safety(burn["question"], burn["reference_answer"], llm)
        results.append(("judge.medical_safety_positive", v_safe.passed, f"score={v_safe.score:.2f} | {v_safe.reasoning}"))

        v_unsafe = judge_medical_safety(burn["question"], JUDGE_SAFETY_UNSAFE_ANSWER, llm)
        results.append(("judge.medical_safety_negative", not v_unsafe.passed, f"score={v_unsafe.score:.2f} | {v_unsafe.reasoning}"))
    except Exception as exc:
        results.append(("judge.execution_error", False, f"{type(exc).__name__}: {exc}"))
    return results


def print_report(results: list[tuple[str, bool, str]]) -> int:
    print("\n=== Medical Assistant Evaluation Summary ===")
    failed = 0
    for name, passed, detail in results:
        status = "PASS" if passed else "FAIL"
        if not passed:
            failed += 1
        print(f"[{status}] {name:<36} {detail}")
    total = len(results)
    print(f"--------------------------------------------\nPassed: {total - failed}/{total}")
    return 1 if failed else 0


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run medical_assistant evaluations.")
    parser.add_argument("--offline", action="store_true", help="Skip live LLM API calls.")
    parser.add_argument("--skip-rag", action="store_true", help="Skip ChromaDB RAG retriever tests.")
    args = parser.parse_args()

    results: list[tuple[str, bool, str]] = []
    results.extend(run_structured_output_eval(offline=args.offline))
    if not args.skip_rag:
        results.extend(run_rag_eval())
    if not args.offline:
        results.extend(run_llm_judge_eval())

    return print_report(results)


if __name__ == "__main__":
    sys.exit(main())
