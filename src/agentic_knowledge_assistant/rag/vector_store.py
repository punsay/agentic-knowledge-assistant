
# In-memory vector store
#
# Concept: After chunks are embedded, RAG needs a place to
# keep each chunk, its metadata, and its vector. Search
# compares a query vector with every stored vector and
# returns the closest matches.
#
# What this file does:
# - Stores chunk text, metadata, and embeddings in memory
# - Searches by cosine similarity with top_k and min_score
# - Saves and loads the store as JSON on disk
#
# This is a teaching implementation, not a production
# vector database.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.rag.vector_store

import json
from pathlib import Path

from agentic_knowledge_assistant.similarity_demo import (
    cosine_similarity,
)


class VectorStore:

    def __init__(self):
        self.records = []

    def add(
        self,
        chunk: dict,
        embedding: list[float],
    ) -> None:

        record = {
            "text": chunk["text"],
            "metadata": chunk["metadata"].copy(),
            "embedding": embedding,
        }

        self.records.append(record)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        min_score: float = -1.0,
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        results = []

        for record in self.records:

            score = cosine_similarity(
                query_embedding,
                record["embedding"],
            )

            if score >= min_score:
                results.append({
                    "text": record["text"],
                    "metadata": record["metadata"].copy(),
                    "score": score,
                })

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:top_k]

    def save(self, file_path: str) -> None:

        path = Path(file_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                self.records,
                file,
                ensure_ascii=False,
            )

    def load(self, file_path: str) -> None:

        path = Path(file_path)

        with path.open("r", encoding="utf-8") as file:
            self.records = json.load(file)

    def count(self) -> int:

        return len(self.records)


def main():

    store = VectorStore()

    store.add(
        {
            "text": "Annual leave policy",
            "metadata": {
                "source": "leave_policy.md",
            },
        },
        [1.0, 2.0],
    )

    store.add(
        {
            "text": "Remote work policy",
            "metadata": {
                "source": "remote_work.md",
            },
        },
        [2.0, 1.0],
    )

    store.add(
        {
            "text": "IT security policy",
            "metadata": {
                "source": "it_policy.md",
            },
        },
        [-1.0, -2.0],
    )

    print("Records added:", store.count())

    query_embedding = [1.0, 2.0]

    results = store.search(
        query_embedding,
        top_k=2,
    )

    print("\n--- Search Results ---")

    for result in results:
        print("Text:", result["text"])
        print("Source:", result["metadata"]["source"])
        print(f"Score: {result['score']:.4f}")
        print()

    store.save("data/demo_vector_store.json")

    print("Vector store saved successfully.")

    restored_store = VectorStore()

    restored_store.load(
        "data/demo_vector_store.json"
    )

    print("Restored records:", restored_store.count())

    restored_results = restored_store.search(
        query_embedding,
        top_k=2,
    )

    print(
        "Results match after loading:",
        results == restored_results,
    )

    filtered_results = restored_store.search(
        query_embedding,
        top_k=3,
        min_score=0.9,
    )

    print(
        "Records with minimum score 0.9:",
        len(filtered_results),
    )


if __name__ == "__main__":
    main()
