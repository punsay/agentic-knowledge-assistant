# LangChain knowledge-base ingestion
#
# Concept: Ingestion is the offline RAG step. Company
# Markdown files are prepared once, stored in Chroma, and
# reused later when a question is asked. Querying should
# not re-read and re-embed the whole knowledge base.
#
# This file is the coordinator. Loading and splitting live
# in documents.py. Embeddings and Chroma setup live in
# models.py and vector_store.py.
#
# What this file does:
# 1. Read the Markdown files from knowledge/.
# 2. Convert each file into a LangChain Document
#    (full text plus metadata such as the source filename).
# 3. Split those documents into smaller overlapping chunks.
# 4. Generate embeddings through OpenAI. This happens
#    inside add_documents(), using the embedding model
#    attached to the Chroma vector store.
# 5. Upsert documents, metadata, and vectors into Chroma.
#    Stable chunk IDs such as leave_policy.md:0 let a
#    later run update the same records.
# 6. Remove obsolete chunk IDs left over from a previous
#    ingestion run, for example after a file shrinks or
#    is deleted.
# 7. Persist the vector database to local storage.
#    Chroma writes to data/chroma because the store is
#    opened with persist_directory.
#
# Run this before retrieval or chat.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.langchain_rag.injest

from .config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)
from .documents import (
    load_documents,
    split_documents,
)
from .vector_store import get_vector_store


def ingest() -> None:
    print("\nLangChain Knowledge Base Ingestion")
    print("-" * 45)

    documents = load_documents()

    print(f"Documents loaded: {len(documents)}")

    for document in documents:
        print(f"  - {document.metadata['source']}")

    chunks = split_documents(documents)

    if not chunks:
        raise RuntimeError("No document chunks generated.")

    print(f"\nChunks generated: {len(chunks)}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Collection: {COLLECTION_NAME}")

    vector_store = get_vector_store()

    # Generate embeddings and upsert documents.
    ids = vector_store.add_documents(
        documents=chunks,
        ids=[chunk.id for chunk in chunks],
    )

    # Remove obsolete chunks from previous ingestion runs.
    existing_ids = set(vector_store.get()["ids"])
    stale_ids = existing_ids - set(ids)

    if stale_ids:
        vector_store.delete(ids=sorted(stale_ids))

    stored = vector_store.get()

    print(f"\nDocuments indexed: {len(ids)}")
    print(f"Obsolete chunks removed: {len(stale_ids)}")
    print(f"Total stored chunks: {len(stored['ids'])}")
    print(f"Database directory: {CHROMA_DIR}")

    print("\nIngestion completed successfully.")


if __name__ == "__main__":
    ingest()