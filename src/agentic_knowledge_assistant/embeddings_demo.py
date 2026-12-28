
# Embeddings demo
#
# Concept: An embedding model turns text into a list of
# numbers (a vector). Similar meanings produce vectors that
# sit close together, which later enables semantic search.
#
# What this file does:
# - Calls the OpenAI embeddings API for a short sample string
# - Prints the model, vector type, dimensions, and a preview
# - Prints token usage and estimated embedding cost
#
# Run:
#     uv run python -m agentic_knowledge_assistant.embeddings_demo

import os

from dotenv import load_dotenv
from openai import OpenAI


def main():
    load_dotenv()

    client = OpenAI()

    model = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )

    text = "Hello"

    response = client.embeddings.create(
        model=model,
        input=text,
    )

    embedding = response.data[0].embedding

    total_tokens = response.usage.total_tokens

    print("Embedding Model:", model)
    print("Input Text:", text)
    print("Embedding Type:", type(embedding))
    print("Embedding Dimensions:", len(embedding))
    print("First 10 Values:", embedding[:10])
    print("Total Tokens:", total_tokens)

    if model == "text-embedding-3-small":
        cost = total_tokens * 0.02 / 1_000_000
        print(f"Estimated Cost: ${cost:.8f}")


if __name__ == "__main__":
    main()
