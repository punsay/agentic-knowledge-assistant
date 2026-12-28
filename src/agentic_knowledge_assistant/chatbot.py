
# Interactive chatbot
#
# Concept: A chatbot keeps conversation history and resends
# it on each turn so the model can remember earlier messages.
# This is still a plain LLM chat: it does not search company
# documents.
#
# What this file does:
# - Runs a terminal chat loop against the Responses API
# - Stores user and assistant messages in memory
# - Supports /help, /reset, /stats, and /exit
# - Tracks tokens and estimated cost for the session
# - Handles API errors without losing conversation history
#
# Run:
#     uv run python -m agentic_knowledge_assistant.chatbot
#     or: uv run agentic-knowledge-assistant

import os
import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()
model = os.getenv("OPENAI_MODEL")

# GPT-6 Luna pricing per million tokens
INPUT_PRICE = 0.10
CACHED_INPUT_PRICE = 0.01
OUTPUT_PRICE = 0.50

def initialize_messages():
    return [
        {
            "role": "developer",
            "content": "You are a helpful assistant."
        }
    ]

def show_help():
    print("\nAvailable commands:")
    print("/help  - Show available commands")
    print("/reset - Clear conversation history")
    print("/stats - Show session statistics")
    print("/exit  - Exit the application\n")


def calculate_cost(usage):
    input_tokens = usage.input_tokens
    output_tokens = usage.output_tokens

    details = usage.input_tokens_details

    cached_tokens = (
        details.cached_tokens or 0
        if details is not None
        else 0
    )

    uncached_tokens = input_tokens - cached_tokens

    input_cost = (
        uncached_tokens * INPUT_PRICE
        + cached_tokens * CACHED_INPUT_PRICE
    ) / 1_000_000

    output_cost = (
        output_tokens * OUTPUT_PRICE
    ) / 1_000_000

    return input_cost + output_cost


def show_stats(stats):
    print("\n--- Session Statistics ---\n")

    print(f"API requests: {stats['requests']}")
    print(f"Input tokens: {stats['input_tokens']}")
    print(f"Output tokens: {stats['output_tokens']}")

    total_tokens = (
        stats["input_tokens"]
        + stats["output_tokens"]
    )

    print(f"Total tokens: {total_tokens}")
    print(f"Estimated cost: ${stats['total_cost']:.6f}\n")


def show_api_error(error):
    if isinstance(error, openai.AuthenticationError):
        print("Authentication failed. Check your API key.")

    elif isinstance(error, openai.PermissionDeniedError):
        print("Permission denied. Check your API access.")

    elif isinstance(error, openai.RateLimitError):
        print("Rate limit or API quota exceeded.")

    elif isinstance(error, openai.NotFoundError):
        print("Requested model or resource was not found.")

    elif isinstance(error, openai.BadRequestError):
        print("Invalid request. Check model parameters.")

    elif isinstance(error, openai.APITimeoutError):
        print("API request timed out. Please try again.")

    elif isinstance(error, openai.APIConnectionError):
        print("Unable to connect to the OpenAI API.")

    else:
        print("An unexpected OpenAI API error occurred.")



def main():
    print("Welcome to Agentic Knowledge Assistant!")
    print(f"Model: {model}")
    show_help()

    messages = initialize_messages()

    stats = {
    "requests": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "total_cost": 0.0
    }

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "/exit":
            show_stats(stats)
            print("Goodbye!")
            break

        if user_input.lower() == "/help":
            show_help()
            continue

        if user_input.lower() == "/stats":
            show_stats(stats)
            continue

        if user_input.lower() == "/reset":
            messages = initialize_messages()
            print("Conversation history cleared.\n")
            continue

        user_message = {
            "role": "user",
            "content": user_input
        }

        request_messages = messages + [user_message]

        try:
            response = client.responses.create(
                model=model,
                input=request_messages,
                reasoning={"effort": "none"},
                temperature=0.1,
                max_output_tokens=300,
                store=False
            )

        except openai.APIError as error:
            print("\nAPI request failed.")
            show_api_error(error)
            print("Conversation history preserved.\n")
            continue

        stats["requests"] += 1

        if response.usage is not None:
            usage = response.usage
            request_cost = calculate_cost(usage)

            stats["input_tokens"] += usage.input_tokens
            stats["output_tokens"] += usage.output_tokens
            stats["total_cost"] += request_cost

            print(f"\nTokens: {usage.total_tokens}")
            print(f"Request cost: ${request_cost:.6f}")

        if response.status == "incomplete":
            print("\nResponse is incomplete.")
            print(response.output_text)
            print(response.incomplete_details)
            print("Conversation history preserved.\n")
            continue

        if response.status != "completed":
            print(f"Unexpected status: {response.status}")
            continue

        assistant_reply = response.output_text

        messages.append(user_message)

        messages.append({
            "role": "assistant",
            "content": assistant_reply
        })

        print(f"\nAssistant: {assistant_reply}\n")


if __name__ == "__main__":
    main()
