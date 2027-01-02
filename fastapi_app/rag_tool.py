from langchain_core.tools import tool

from fastapi_app.retriever import retriever


@tool
def search_knowledge(question: str) -> str:
    """Search the local knowledge base and return relevant information."""

    documents = retriever.invoke(question)

    return "\n\n".join(
        document.page_content
        for document in documents
    )