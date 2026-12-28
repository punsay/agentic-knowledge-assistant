
# LLM API demo
#
# Concept: A chat model is called through an API. You send
# instructions and conversation messages, and the model
# returns generated text plus metadata such as token usage.
#
# What this file currently does:
# - Loads OPENAI_MODEL and the API key from .env
# - Sends a short multi-turn conversation to the Responses API
# - Prints the model reply and the temperature used
#
# Commented sections below show earlier experiments:
# response metadata, token usage, incomplete responses,
# and estimated API cost.
#
# Run:
#     uv run python -m agentic_knowledge_assistant.llm_demo

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

model = os.getenv("OPENAI_MODEL")

messages = [
    {
        "role": "developer",
        "content": "You are a helpful GenAI tutor."
    },
    {
        "role": "user",
        "content": "My name is Prakhar."
    },
    {
        "role": "assistant",
        "content": "Nice to meet you, Prakhar!"
    },
    {
        "role": "user",
        "content": "What is my name?"
    }
]

response = client.responses.create(
    model=model,
    input=messages,
    reasoning={"effort": "none"},
    max_output_tokens=1000,
    store=False,
    temperature=0.1
)

print(response.output_text)

## print(response.output_text)

## print(response.model_dump_json(indent=2))

# print("\n--- Generated Response ---\n")
# print(response.output_text)

# print("\n--- Response Metadata ---\n")
# print("Response ID:", response.id)
# print("Model:", response.model)
print("Temperature:", response.temperature)
# print("Status:", response.status)

# if response.usage is not None:
#     print("\n--- Token Usage ---\n")
#     print("Input tokens:", response.usage.input_tokens)
#     print("Output tokens:", response.usage.output_tokens)
#     print("Total tokens:", response.usage.total_tokens)

# if response.status == "incomplete":
#     print("Incomplete details:", response.incomplete_details)


# # GPT-6.2 Sol pricing per million tokens
# INPUT_PRICE = 2.0
# CACHED_INPUT_PRICE = 0.10
# OUTPUT_PRICE = 10.0

# GPT-6 Luna pricing per million tokens

# INPUT_PRICE = 0.10
# CACHED_INPUT_PRICE = 0.01
# OUTPUT_PRICE = 0.50

# if response.usage is not None:
#     input_tokens = response.usage.input_tokens
#     output_tokens = response.usage.output_tokens

#     cached_tokens = (
#         response.usage.input_tokens_details.cached_tokens
#         or 0
#     )

#     uncached_tokens = input_tokens - cached_tokens

#     input_cost = (
#         uncached_tokens * INPUT_PRICE
#         + cached_tokens * CACHED_INPUT_PRICE
#     ) / 1_000_000

#     output_cost = (
#         output_tokens * OUTPUT_PRICE
#     ) / 1_000_000

#     total_cost = input_cost + output_cost

#     print("\n--- Estimated API Cost ---\n")
#     print(f"Cached tokens: {cached_tokens}")
#     print(f"Input cost: ${input_cost:.6f}")
#     print(f"Output cost: ${output_cost:.6f}")
#     print(f"Total cost: ${total_cost:.6f}")


