from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_app.model import model
from langchain_app.retriever import retriever

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


prompt = ChatPromptTemplate.from_template(
    """
Answer the question using only the provided context.

Context:
{context}

Question:
{question}
"""
)


def get_context(question):
    documents = retriever.invoke(question)

    return "\n\n".join(
        document.page_content
        for document in documents
    )


chain = (
        {
            "context": get_context,
            "question": RunnablePassthrough()
        }
        | prompt
        | model
        | StrOutputParser()
)


answer = chain.invoke(
    "What is MCP?"
)

print(answer)