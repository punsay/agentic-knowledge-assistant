# RAG package
#
# Retrieval-Augmented Generation (RAG) answers questions
# using company documents instead of relying only on the
# model's built-in knowledge.
#
# Pipeline:
# 1. Load documents
# 2. Split them into overlapping chunks
# 3. Embed the chunks and store the vectors
# 4. Retrieve the most similar chunks for a question
# 5. Ask the LLM to answer using only that retrieved context
#
# Later files add query rewriting and conversation memory
# so follow-up questions still retrieve the right chunks.
