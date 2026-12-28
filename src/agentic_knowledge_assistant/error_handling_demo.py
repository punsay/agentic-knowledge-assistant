
# API error-handling demo
#
# Concept: Production LLM calls can fail. Catch specific
# API errors and inspect response status instead of assuming
# every request succeeds.
#
# What this file does:
# - Sends one short request to the Responses API
# - Prints the answer when the response completed
# - Reports incomplete or unexpected response status
# - Maps common OpenAI errors to readable messages
#   (auth, permission, missing model, rate limit, timeout,
#   connection, and generic API errors)
#
# Run:
#     uv run python -m agentic_knowledge_assistant.error_handling_demo

import os
import openai

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

model = os.getenv("OPENAI_MODEL")

try:
    client = OpenAI()

    response = client.responses.create(
        model=model,
        instructions="You are a helpful GenAI tutor.",
        input="Explain RAG in one sentence.",
        reasoning={"effort": "none"},
        temperature=0.1,
        max_output_tokens=30,
        store=False
    )

    if response.status == "completed":
        print(response.output_text)

    elif response.status == "incomplete":
        print("Response is incomplete.")
        print(response.output_text)
        print(response.incomplete_details)

    else:
        print("Response status:", response.status)

except openai.AuthenticationError:
    print("Authentication failed. Check your API key.")

except openai.PermissionDeniedError:
    print("Permission denied. Check your API access.")

except openai.NotFoundError:
    print("Requested model or resource was not found.")

except openai.RateLimitError:
    print("Rate limit or API quota exceeded.")

except openai.BadRequestError:
    print("Invalid request. Check model parameters.")

except openai.APITimeoutError:
    print("The API request timed out.")

except openai.APIConnectionError:
    print("Unable to connect to the OpenAI API.")

except openai.APIError:
    print("An OpenAI API or SDK error occurred.")

