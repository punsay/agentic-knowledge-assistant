from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from .config import (
    KNOWLEDGE_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_documents() -> list[Document]:
    documents = []

    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")

        if not content.strip():
            continue

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": path.name,
                },
            )
        )

    if not documents:
        raise RuntimeError(
            f"No Markdown documents found in {KNOWLEDGE_DIR}"
        )

    return documents


def split_documents(
    documents: list[Document],
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    chunks = []

    for document in documents:
        document_chunks = splitter.split_documents(
            [document]
        )

        for index, chunk in enumerate(document_chunks):
            chunk.metadata["chunk_id"] = index

            chunk.id = (
                f"{chunk.metadata['source']}:{index}"
            )

            chunks.append(chunk)

    return chunks