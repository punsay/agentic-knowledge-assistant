
# Cosine similarity demo
#
# Concept: Cosine similarity measures how closely two vectors
# point in the same direction. A score near 1.0 means very
# similar, near 0.0 means unrelated, and near -1.0 means
# opposite.
#
# What this file does:
# - Implements cosine similarity with NumPy
# - Compares a few 2D example vectors
# - Shows that scaled copies score 1.0, perpendicular
#   vectors score 0.0, and opposite vectors score -1.0
#
# This function is reused later by semantic search and the
# vector store.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.similarity_demo

import numpy as np


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:

    a = np.array(vector_a)
    b = np.array(vector_b)

    dot_product = np.dot(a, b)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")

    similarity = dot_product / (norm_a * norm_b)

    return float(similarity)


def main():
    vector_a = [1, 2]
    vector_b = [2, 4]
    vector_c = [-2, 1]
    vector_d = [-1, -2]

    print("Vector A:", vector_a)
    print("Vector B:", vector_b)
    print("Vector C:", vector_c)
    print("Vector D:", vector_d)

    print(
        f"A vs B: "
        f"{cosine_similarity(vector_a, vector_b):.4f}"
    )

    print(
        f"A vs C: "
        f"{cosine_similarity(vector_a, vector_c):.4f}"
    )

    print(
        f"A vs D: "
        f"{cosine_similarity(vector_a, vector_d):.4f}"
    )


if __name__ == "__main__":
    main()
