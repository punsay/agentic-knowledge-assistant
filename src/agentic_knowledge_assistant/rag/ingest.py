
# Document ingestion
#
# Concept: Ingestion is the offline RAG step. Documents are
# prepared once, then reused at query time. Querying should
# not re-embed the whole knowledge base on every question.
#
# What this file does:
# 1. Load documents from knowledge/
# 2. Split them into overlapping chunks
# 3. Embed every chunk
# 4. Store chunks and vectors
# 5. Save the store to data/vector_store.json
#
# Run this before retriever, pipeline, or chat demos.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.rag.ingest

from pathlib import Path

from agentic_knowledge_assistant.rag.document_loader import (
    load_documents,
)
from agentic_knowledge_assistant.rag.chunker import (
    chunk_documents,
)
from agentic_knowledge_assistant.rag.embeddings import (
    EmbeddingService,
)
from agentic_knowledge_assistant.rag.vector_store import (
    VectorStore,
)


KNOWLEDGE_DIRECTORY = "knowledge"
VECTOR_STORE_PATH = "data/vector_store.json"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def main():

    print("Starting document ingestion...\n")

    # Step 1: Load documents.
    documents = load_documents(
        KNOWLEDGE_DIRECTORY
    )

    print("Documents loaded:", len(documents))

    if not documents:
        print("No documents found. Ingestion stopped.")
        return

    # Step 2: Split documents into chunks.
    chunks = chunk_documents(
        documents,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    print("Chunks generated:", len(chunks))

    if not chunks:
        print("No chunks found. Ingestion stopped.")
        return

    # Step 3: Extract chunk text.
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    # Step 4: Generate embeddings.
    embedding_service = EmbeddingService()

    print(
        "Embedding model:",
        embedding_service.model,
    )

    print("Generating embeddings...")

    embeddings = embedding_service.embed_texts(
        texts
    )

    print("Embeddings generated:", len(embeddings))
    print("Embedding dimensions:", len(embeddings[0]))

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk and embedding counts do not match."
        )

    # Step 5: Create and populate vector store.
    store = VectorStore()

    for chunk, embedding in zip(
        chunks,
        embeddings,
        strict=True,
    ):
        store.add(chunk, embedding)

    print("Vector store records:", store.count())

    # Step 6: Persist vector store.
    store.save(VECTOR_STORE_PATH)

    file_size = Path(
        VECTOR_STORE_PATH
    ).stat().st_size

    # Step 7: Display ingestion statistics.
    print("\n--- Ingestion Summary ---")
    print("Documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Stored records:", store.count())
    print("Embedding tokens:", embedding_service.total_tokens)

    print(
        f"Estimated cost: "
        f"${embedding_service.estimated_cost():.8f}"
    )

    print("Vector store:", VECTOR_STORE_PATH)

    print(
        f"File size: {file_size / 1024:.2f} KiB"
    )

    print("\nDocument ingestion completed successfully.")


if __name__ == "__main__":
    main()
