
# Embedding service
#
# Concept: The same embedding model must be used for stored
# chunks and for user questions, otherwise similarity scores
# are not comparable.
#
# What this file does:
# - Wraps the OpenAI embeddings API
# - Embeds many texts in one request, or a single query
# - Tracks total embedding tokens used
# - Estimates cost for the configured embedding model
#
# Used by ingest.py, retriever.py, and the RAG pipeline.

import os

from dotenv import load_dotenv
from openai import OpenAI


class EmbeddingService:

    def __init__(self):
        load_dotenv()

        self.client = OpenAI()

        self.model = os.getenv(
            "OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-small",
        )

        self.total_tokens = 0

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )

        self.total_tokens += response.usage.total_tokens

        embeddings = [
            item.embedding
            for item in sorted(
                response.data,
                key=lambda item: item.index,
            )
        ]

        return embeddings

    def embed_query(
        self,
        query: str,
    ) -> list[float]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        return self.embed_texts([query])[0]

    def estimated_cost(self) -> float:

        prices = {
            "text-embedding-3-small": 0.02,
            "text-embedding-3-large": 0.13,
        }

        if self.model not in prices:
            raise ValueError(
                f"Pricing not configured for {self.model}"
            )

        return (
            self.total_tokens
            * prices[self.model]
            / 1_000_000
        )
