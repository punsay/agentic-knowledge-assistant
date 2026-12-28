from langchain_core.tools import tool

from .retriever import retrieve, format_context


@tool
def search_company_knowledge(query: str) -> str:
    """Search company policies for information about
    leave, remote work, expenses, health insurance,
    and IT policies.

    Args:
        query: Standalone company policy question.
    """

    chunks = retrieve(query)

    if not chunks:
        return "No relevant company policy found."

    return format_context(chunks)