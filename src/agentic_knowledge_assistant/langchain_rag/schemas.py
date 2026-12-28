from pydantic import BaseModel, Field


class GroundedAnswer(BaseModel):

    answer: str = Field(
        description=(
            "Answer grounded exclusively in "
            "the retrieved company policy context."
        ),
    )

    sources: list[str] = Field(
        description=(
            "Source identifiers used to support "
            "the answer, such as leave_policy.md:0."
        ),
    )

    has_sufficient_context: bool = Field(
        description=(
            "Whether the retrieved context contains "
            "enough information to answer the question."
        ),
    )