from dataclasses import dataclass

from langchain_core.messages import (
    BaseMessage,
    AIMessage,
)
from langchain_core.callbacks import (
    UsageMetadataCallbackHandler,
)

from .chains import (
    build_rewrite_chain,
    build_answer_chain,
)
from .retriever import (
    RetrievedChunk,
    retrieval_chain,
    format_context,
)
from .schemas import GroundedAnswer


INSUFFICIENT_CONTEXT = (
    "I don't have sufficient information in "
    "the company knowledge base to answer that question."
)


@dataclass
class PipelineResult:
    answer: GroundedAnswer
    search_question: str
    chunks: list[RetrievedChunk]
    generation_called: bool


class RAGPipeline:

    def __init__(self):
        self.rewrite_chain = build_rewrite_chain()
        self.answer_chain = build_answer_chain()
        self.usage = UsageMetadataCallbackHandler()

    def invoke(
        self,
        question: str,
        history: list[BaseMessage],
    ) -> PipelineResult:

        config = {
            "callbacks": [self.usage],
        }

        search_question = question

        # Resolve conversational follow-up questions.
        if history:
            rewritten = self.rewrite_chain.invoke(
                {
                    "question": question,
                    "history": history,
                },
                config=config,
            ).strip()

            if rewritten:
                search_question = rewritten

        # Retrieve relevant knowledge.
        chunks = retrieval_chain.invoke(
            search_question
        )

        # Avoid unnecessary answer generation.
        if not chunks:
            return PipelineResult(
                answer=GroundedAnswer(
                    answer=INSUFFICIENT_CONTEXT,
                    sources=[],
                    has_sufficient_context=False,
                ),
                search_question=search_question,
                chunks=[],
                generation_called=False,
            )

        context = format_context(chunks)

        result = self.answer_chain.invoke(
            {
                "context": context,
                "question": search_question,
            },
            config=config,
        )

        if result["parsing_error"] is not None:
            raise RuntimeError(
                "Failed to parse structured answer."
            ) from result["parsing_error"]

        answer = result["parsed"]

        if not isinstance(answer, GroundedAnswer):
            raise RuntimeError(
                "No valid structured answer returned."
            )

        valid_sources = {
            chunk.source_id
            for chunk in chunks
        }

        # Reject invented citations.
        invalid_sources = (
            set(answer.sources) - valid_sources
        )

        if (
            not answer.has_sufficient_context
            or not answer.sources
            or invalid_sources
            or not answer.answer.strip()
        ):
            answer = GroundedAnswer(
                answer=INSUFFICIENT_CONTEXT,
                sources=[],
                has_sufficient_context=False,
            )
        else:
            answer.sources = list(
                dict.fromkeys(answer.sources)
            )

        return PipelineResult(
            answer=answer,
            search_question=search_question,
            chunks=chunks,
            generation_called=True,
        )