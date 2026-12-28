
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

