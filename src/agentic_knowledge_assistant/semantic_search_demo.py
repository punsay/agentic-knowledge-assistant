
# Semantic search demo
#
# Concept: Semantic search finds documents by meaning, not
# by exact keyword match. Embed the query and each document,
# then rank documents by cosine similarity.
#
# What this file does:
# - Embeds a small in-memory set of policy sentences
# - Asks the user for a question and embeds that query
# - Ranks all documents by similarity
# - Prints the top 2 matches plus embedding token cost
#
# This is a simplified search over whole sentences. The RAG
# package later does the same idea over chunked documents
# stored on disk.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.semantic_search_demo

import os

from dotenv import load_dotenv
from openai import OpenAI

from agentic_knowledge_assistant.similarity_demo import (
    cosine_similarity,
)


def main():
    load_dotenv()

    client = OpenAI()

    model = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )

    documents = [
        "Employees receive 24 annual leave days.",
        "Employees can work remotely three days per week.",
        "Expense claims must be submitted within 30 days.",
        "Employees must reset their passwords every 90 days.",
        "Employees receive medical insurance coverage.",
    ]

    query = input("Enter your question: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    # Generate document embeddings in one API request.
    document_response = client.embeddings.create(
        model=model,
        input=documents,
    )

    document_embeddings = [
        item.embedding
        for item in document_response.data
    ]

    # Generate the query embedding.
    query_response = client.embeddings.create(
        model=model,
        input=query,
    )

    query_embedding = query_response.data[0].embedding

    # Compare the query against every document.
    results = []

    for document, embedding in zip(
        documents,
        document_embeddings,
    ):
        score = cosine_similarity(
            query_embedding,
            embedding,
        )

        results.append({
            "document": document,
            "score": score,
        })

    # Sort by similarity, highest first.
    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    # Display the ranked results.
    print("\n--- Ranked Documents ---")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Document: {result['document']}")

    # Retrieve the top 2 documents.
    top_k = 2
    retrieved_documents = results[:top_k]

    print(f"\n--- Top {top_k} Retrieved Documents ---")

    for result in retrieved_documents:
        print(result["document"])

    # Calculate embedding usage.
    total_tokens = (
        document_response.usage.total_tokens
        + query_response.usage.total_tokens
    )

    print(f"\nTotal Embedding Tokens: {total_tokens}")

    if model == "text-embedding-3-small":
        cost = total_tokens * 0.02 / 1_000_000
        print(f"Estimated Cost: ${cost:.8f}")


if __name__ == "__main__":
    main()
