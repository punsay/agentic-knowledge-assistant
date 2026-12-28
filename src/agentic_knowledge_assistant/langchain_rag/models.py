from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import EMBEDDING_MODEL, get_chat_model_name


def get_chat_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=get_chat_model_name(),
        use_responses_api=True,
        max_retries=2,
        timeout=60,
    )


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
    )