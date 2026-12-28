from langchain_chroma import Chroma

from .config import CHROMA_DIR, COLLECTION_NAME
from .models import get_embeddings


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        collection_configuration={
            "hnsw": {
                "space": "cosine",
            },
        },
    )