
# Document chunker
#
# Concept: Long documents are split into smaller overlapping
# chunks. Retrieval then returns a focused passage instead
# of an entire policy file. Overlap helps keep sentences
# that sit on a chunk boundary from being lost.
#
# What this file does:
# - Splits text into fixed-size character windows
# - Uses a configurable overlap between neighboring chunks
# - Copies document metadata onto each chunk and assigns
#   a chunk_id such as leave_policy.md:0
#
# Run:
#     uv run python -m agentic_knowledge_assistant.rag.chunker

from agentic_knowledge_assistant.rag.document_loader import (
    load_documents,
)


def chunk_text(
    text: str,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Overlap must be non-negative "
            "and smaller than chunk size."
        )

    chunks = []

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = text[start:end]

        chunks.append(chunk)

        if end == len(text):
            break

        start = end - chunk_overlap

    return chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[dict]:

    all_chunks = []

    for document in documents:

        text_chunks = chunk_text(
            document["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for index, text in enumerate(text_chunks):

            all_chunks.append({
                "text": text,
                "metadata": {
                    **document["metadata"],
                    "chunk_index": index,
                    "chunk_id": (
                        f"{document['metadata']['source']}"
                        f":{index}"
                    ),
                },
            })

    return all_chunks


def main():
    documents = load_documents("knowledge")

    chunks = chunk_documents(
        documents,
        chunk_size=300,
        chunk_overlap=50,
    )

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))

    for chunk in chunks:
        print("\n--- Chunk ---")
        print("ID:", chunk["metadata"]["chunk_id"])
        print("Source:", chunk["metadata"]["source"])
        print("Characters:", len(chunk["text"]))
        print("Text:")
        print(chunk["text"])


if __name__ == "__main__":
    main()
