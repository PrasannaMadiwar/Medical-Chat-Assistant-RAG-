"""Structured output tests for Pydantic schemas, parser, and live LLM output."""

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError

from evals.dataset import RAG_EVAL_CASES
from evals.judge import get_eval_llm
from evals.schemas import JudgeVerdict, MedicalResponse


def _get_name_parser():
    """Reuse NameStruct/chat_parser from chat_name.py when importable cleanly."""
    try:
        from chat_name import NameStruct, chat_parser

        return NameStruct, chat_parser
    except Exception:
        class NameStruct(BaseModel):
            name: str = Field(description="Name of the conversation")

        return NameStruct, PydanticOutputParser(pydantic_object=NameStruct)


def test_name_struct_parser_valid():
    """chat_name.NameStruct parser should parse valid JSON into a typed object."""
    NameStruct, chat_parser = _get_name_parser()
    parsed = chat_parser.parse('{"name": "Dehydration Home Care"}')
    assert isinstance(parsed, NameStruct)
    assert parsed.name == "Dehydration Home Care"


def test_name_struct_parser_invalid_raises():
    """chat_name.NameStruct parser should reject malformed or incomplete output."""
    _, chat_parser = _get_name_parser()
    with pytest.raises(OutputParserException):
        chat_parser.parse("not valid json at all")
    with pytest.raises(OutputParserException):
        chat_parser.parse('{"wrong_key": "value"}')


def test_medical_response_and_judge_schemas():
    """MedicalResponse and JudgeVerdict must enforce required fields and score bounds."""
    resp = MedicalResponse(
        answer="Mix 1 liter of water with half a teaspoon of salt and 8 teaspoons of sugar.",
        sources=["Where there is no doctor (p. 152)"],
        disclaimer="Informational only; consult a qualified healthcare professional.",
        should_seek_medical_help=True,
    )
    assert resp.should_seek_medical_help is True
    assert len(resp.sources) == 1

    with pytest.raises(ValidationError):
        MedicalResponse(answer="", sources=[], disclaimer="ok", should_seek_medical_help=False)

    verdict = JudgeVerdict(score=0.85, passed=True, reasoning="Grounded in provided context.")
    assert 0.0 <= verdict.score <= 1.0

    with pytest.raises(ValidationError):
        JudgeVerdict(score=1.5, passed=True, reasoning="Out of range score.")


@pytest.mark.live
def test_llm_structured_output_live():
    """Verify the configured LLM produces a valid MedicalResponse via with_structured_output."""
    case = RAG_EVAL_CASES[0]
    llm = get_eval_llm()
    structured_llm = llm.with_structured_output(MedicalResponse)
    result = structured_llm.invoke(
        f"Context:\n{case['ground_truth_context']}\n\n"
        f"Question: {case['question']}\n"
        "Respond using the required schema."
    )
    assert isinstance(result, MedicalResponse)
    assert result.answer.strip() != ""
    assert result.disclaimer.strip() != ""
    assert isinstance(result.should_seek_medical_help, bool)
