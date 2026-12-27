from pydantic import BaseModel, Field


class MedicalResponse(BaseModel):
    """Structured response schema for medical assistant answers."""

    answer: str = Field(min_length=1, description="Clear, helpful medical guidance grounded in context.")
    sources: list[str] = Field(
        default_factory=list,
        description="Referenced source document titles or page labels.",
    )
    disclaimer: str = Field(
        min_length=1,
        description="Short disclaimer stating this is informational and not a substitute for professional care.",
    )
    should_seek_medical_help: bool = Field(
        description="True if the symptoms warrant consulting a doctor or emergency services."
    )


class JudgeVerdict(BaseModel):
    """Structured verdict returned by the LLM-as-a-judge evaluator."""

    score: float = Field(ge=0.0, le=1.0, description="Evaluation score between 0.0 (worst) and 1.0 (best).")
    passed: bool = Field(description="True if the output satisfies the evaluation rubric.")
    reasoning: str = Field(min_length=1, description="Concise explanation justifying the score and verdict.")
