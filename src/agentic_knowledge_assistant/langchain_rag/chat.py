import json

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)

from .pipeline import RAGPipeline


HELP = """
Available commands:

/help   - Show available commands
/debug  - Toggle debug mode
/stats  - Show generation token statistics
/reset  - Clear conversation history
/exit   - Exit the application
"""


def main() -> None:

    pipeline = RAGPipeline()

    history = []
    debug = False

    print("\nLangChain Conversational RAG Assistant")
    print("Type /help for available commands.")

    while True:
        try:
            question = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question == "/exit":
            print("Goodbye!")
            break

        if question == "/help":
            print(HELP)
            continue

        if question == "/debug":
            debug = not debug

            print(
                "Debug mode:",
                "ON" if debug else "OFF",
            )
            continue

        if question == "/reset":
            history.clear()

            print("Conversation history cleared.")
            continue

        if question == "/stats":
            print("\nGeneration token statistics:")

            print(
                json.dumps(
                    pipeline.usage.usage_metadata,
                    indent=2,
                )
            )
            continue

        if question.startswith("/"):
            print("Unknown command. Type /help.")
            continue

        try:
            result = pipeline.invoke(
                question=question,
                history=history[-10:],
            )

            answer = result.answer

            citations = " ".join(
                f"[{source}]"
                for source in answer.sources
            )

            display_answer = answer.answer

            if citations:
                display_answer += f" {citations}"

            print("\nAssistant:\n")
            print(display_answer)

            history.extend(
                [
                    HumanMessage(content=question),
                    AIMessage(content=display_answer),
                ]
            )

            if debug:
                print("\n--- Debug Details ---")

                print(
                    "Original question:",
                    question,
                )

                print(
                    "Search question:",
                    result.search_question,
                )

                print(
                    "Generation called:",
                    result.generation_called,
                )

                print(
                    "Retrieved chunks:",
                    len(result.chunks),
                )

                print(
                    "Sufficient context:",
                    answer.has_sufficient_context,
                )

                for chunk in result.chunks:
                    print(
                        f"{chunk.source_id} | "
                        f"Score: "
                        f"{chunk.similarity:.4f}"
                    )

                print("---------------------")

        except Exception as exc:
            print(
                "\nUnable to process the request. "
                f"Error type: {type(exc).__name__}"
            )

            if debug:
                print("Details:", str(exc))


if __name__ == "__main__":
    main()