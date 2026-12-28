import os

from dotenv import load_dotenv
from pathlib import Path

load_dotenv()


def get_chat_model_name() -> str:
    model = os.getenv("OPENAI_MODEL")

    if not model:
        raise RuntimeError(
            "OPENAI_MODEL is missing from the environment."
        )

    return model


EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)

TOP_K = 3
MIN_SIMILARITY = 0.3

PROJECT_ROOT = Path(__file__).resolve().parents[3]

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"

COLLECTION_NAME = "company_knowledge"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100