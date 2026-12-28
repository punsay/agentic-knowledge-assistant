from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from .config import TOP_K, MIN_SIMILARITY
from .vector_store import get_vector_store


@dataclass
class RetrievedChunk:
    document: Document
    similarity: float

    @property
    def source_id(self) -> str:
        metadata = self.document.metadata

        return (
            f"{metadata['source']}:"
            f"{metadata['chunk_id']}"
        )


def retrieve(question: str) -> list[RetrievedChunk]:
    store = get_vector_store()

    results = store.similarity_search_with_score(
        question,
        k=TOP_K,
    )

    chunks = []

    for document, distance in results:
        similarity = 1 - distance

        if similarity >= MIN_SIMILARITY:
            chunks.append(
                RetrievedChunk(
                    document=document,
                    similarity=similarity,
                )
            )

    return chunks


def format_context(
    chunks: list[RetrievedChunk],
) -> str:

    return "\n\n".join(
        f"[{chunk.source_id}]\n"
        f"{chunk.document.page_content}"
        for chunk in chunks
    )


retrieval_chain = RunnableLambda(retrieve)

context_chain = (
    retrieval_chain
    | RunnableLambda(format_context)
)