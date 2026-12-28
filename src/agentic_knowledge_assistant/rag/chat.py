
# Conversational RAG chat
#
# Concept: This is the end-to-end learning demo. It answers
# questions from the ingested knowledge base, remembers the
# conversation, and rewrites follow-up questions before search.
#
# What this file does:
# - Starts an interactive terminal assistant
# - Calls ConversationalRAG for each user question
# - Supports /help, /reset, /stats, /debug, and /exit
# - In debug mode, shows the rewritten search question and
#   retrieved chunk IDs with similarity scores
#
# Requires ingest.py to have been run first.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.rag.chat

from openai import OpenAIError

from agentic_knowledge_assistant.rag.conversation import (
    ConversationalRAG,
)


def show_stats(assistant):

    stats = assistant.stats()

    print("\n--- Session Statistics ---")

    for key, value in stats.items():

        if key == "embedding_cost":
            print(f"{key}: ${value:.8f}")
        else:
            print(f"{key}: {value}")

    total_tokens = (
        stats["embedding_tokens"]
        + stats["rewrite_input_tokens"]
        + stats["rewrite_output_tokens"]
        + stats["generation_input_tokens"]
        + stats["generation_output_tokens"]
    )

    print("Total API tokens:", total_tokens)


def main():

    assistant = ConversationalRAG()

    debug = False

    print("Conversational RAG Knowledge Assistant")
    print("Type /help for available commands.")

    while True:

        try:

            question = input("\nYou: ").strip()

            if not question:
                continue

            command = question.lower()

            if command == "/exit":
                show_stats(assistant)
                break

            if command == "/help":

                print("\nAvailable commands:")
                print("/help  - Show available commands")
                print("/reset - Clear conversation memory")
                print("/stats - Show token usage")
                print("/debug - Toggle retrieval details")
                print("/exit  - Exit the application")

                continue

            if command == "/reset":

                assistant.reset()

                print("Conversation memory cleared.")

                continue

            if command == "/stats":

                show_stats(assistant)

                continue

            if command == "/debug":

                debug = not debug

                print(
                    "Debug mode:",
                    "ON" if debug else "OFF",
                )

                continue

            result = assistant.ask(question)

            print("\nAssistant:")
            print(result["answer"])

            if debug:

                print("\n--- Debug Details ---")

                print(
                    "Original question:",
                    result["original_question"],
                )

                print(
                    "Search question:",
                    result["search_question"],
                )

                print(
                    "Generation called:",
                    result["generation_called"],
                )

                print(
                    "Retrieved chunks:",
                    len(result["retrieved_chunks"]),
                )

                for chunk in result["retrieved_chunks"]:

                    print(
                        f"{chunk['metadata']['chunk_id']} "
                        f"| Score: {chunk['score']:.4f}"
                    )

        except OpenAIError as error:

            print(
                "\nAPI request failed:",
                type(error).__name__,
            )

        except (ValueError, RuntimeError) as error:

            print("\nError:", error)

        except (KeyboardInterrupt, EOFError):

            print("\nExiting assistant.")

            show_stats(assistant)

            break


if __name__ == "__main__":
    main()
