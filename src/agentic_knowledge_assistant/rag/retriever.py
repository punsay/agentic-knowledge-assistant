
# Document retriever
#
# Concept: Retrieval is the "R" in RAG. The user question
# is embedded, compared with stored chunk vectors, and the
# most similar chunks are returned as evidence.
#
# What this file does:
# - Loads the saved vector store from data/vector_store.json
# - Embeds the question
# - Returns the top matching chunks above a minimum score
# - Prints source, chunk ID, score, and chunk text
#
# Requires ingest.py to have been run first.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.rag.retriever

from agentic_knowledge_assistant.rag.embeddings import (
    EmbeddingService,
)
from agentic_knowledge_assistant.rag.vector_store import (
    VectorStore,
)


class Retriever:

    def __init__(
        self,
        vector_store_path: str = "data/vector_store.json",
        top_k: int = 3,
        min_score: float = 0.3,
    ):

        self.top_k = top_k
        self.min_score = min_score

        self.store = VectorStore()

        self.store.load(vector_store_path)

        self.embedding_service = EmbeddingService()

    def retrieve(
        self,
        question: str,
    ) -> list[dict]:

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        query_embedding = (
            self.embedding_service.embed_query(question)
        )

        results = self.store.search(
            query_embedding=query_embedding,
            top_k=self.top_k,
            min_score=self.min_score,
        )

        return results


def main():

    retriever = Retriever()

    print("RAG Document Retriever")
    print("Embedding model:", retriever.embedding_service.model)
    print("Vector store records:", retriever.store.count())
    print("Top-K:", retriever.top_k)
    print("Minimum similarity:", retriever.min_score)

    print("\nType /exit to quit.")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() == "/exit":
            break

        if not question:
            print("Question cannot be empty.")
            continue

        results = retriever.retrieve(question)

        print("\n--- Retrieved Documents ---")

        if not results:
            print("No sufficiently similar documents found.")
            continue

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")

            print(
                "Source:",
                result["metadata"]["source"],
            )

            print(
                "Chunk ID:",
                result["metadata"]["chunk_id"],
            )

            print(f"Score: {result['score']:.4f}")

            print("Text:")
            print(result["text"])

        print(
            "\nCumulative embedding tokens:",
            retriever.embedding_service.total_tokens,
        )

        print(
            f"Estimated embedding cost: "
            f"${retriever.embedding_service.estimated_cost():.8f}"
        )

    print("\n--- Session Summary ---")

    print(
        "Total embedding tokens:",
        retriever.embedding_service.total_tokens,
    )

    print(
        f"Total estimated cost: "
        f"${retriever.embedding_service.estimated_cost():.8f}"
    )


if __name__ == "__main__":
    main()
