
# Conversational RAG
#
# Concept: A useful knowledge assistant needs both retrieval
# and memory. This file combines query rewriting, the RAG
# pipeline, and conversation history.
#
# What this file does:
# - Rewrites the latest question using recent history
# - Runs the RAG pipeline on the standalone search question
# - Stores the original user question and the assistant answer
# - Supports reset and session token/cost statistics
#
# Used by rag/chat.py. This file has no CLI of its own.

from agentic_knowledge_assistant.rag.pipeline import (
    RAGPipeline,
)
from agentic_knowledge_assistant.rag.query_rewriter import (
    QueryRewriter,
)


class ConversationalRAG:

    def __init__(self):

        self.pipeline = RAGPipeline()

        self.rewriter = QueryRewriter()

        self.history = []

    def ask(self, question: str) -> dict:

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        standalone_question = (
            self.rewriter.rewrite(
                question,
                self.history,
            )
        )

        result = self.pipeline.answer(
            standalone_question
        )

        # Store the conversation only after
        # successful pipeline execution.
        self.history.extend([
            {
                "role": "user",
                "content": question,
            },
            {
                "role": "assistant",
                "content": result["answer"],
            },
        ])

        result["original_question"] = question

        result["search_question"] = (
            standalone_question
        )

        return result

    def reset(self):

        self.history.clear()

    def stats(self) -> dict:

        return {
            "conversation_messages": len(
                self.history
            ),
            "embedding_tokens": (
                self.pipeline.retriever
                .embedding_service.total_tokens
            ),
            "embedding_cost": (
                self.pipeline.retriever
                .embedding_service.estimated_cost()
            ),
            "rewrite_input_tokens": (
                self.rewriter.total_input_tokens
            ),
            "rewrite_output_tokens": (
                self.rewriter.total_output_tokens
            ),
            "generation_input_tokens": (
                self.pipeline.total_input_tokens
            ),
            "generation_output_tokens": (
                self.pipeline.total_output_tokens
            ),
        }
