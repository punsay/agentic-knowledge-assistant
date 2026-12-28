# Tokenization demo
#
# Concept: An LLM does not read text as letters or words.
# It first splits text into tokens, then works with token IDs.
#
# What this file does:
# - Loads the o200k_base tokenizer used by recent OpenAI models
# - Encodes a sample string into token IDs
# - Prints each token ID and the text it represents
# - Decodes the IDs back to the original string
#
# Run:
#     uv run python -m agentic_knowledge_assistant.tokenization_demo

import tiktoken

encoding = tiktoken.get_encoding("o200k_base")

text = "नमस्ते दुनिया"

tokens = encoding.encode(text)

print("Original text:", text)
print("Token IDs:", tokens)
print("Token count:", len(tokens))

for token in tokens:
    print(token, "->", repr(encoding.decode([token])))

decoded_text = encoding.decode(tokens)

print("Decoded text:", decoded_text)
