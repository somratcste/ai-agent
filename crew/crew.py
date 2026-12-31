import os

from crewai import Crew, Process

from crew.agents import (
    researcher,
    coder,
    reviewer
)

from crew.tasks import (
    research_task,
    coding_task,
    review_task,
    memory_task
)

from crew.llm import (
    API_KEY,
    BASE_URL,
    manager_llm
)


EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001"
).strip()

embedder_config = {
    "provider": "openai",
    "config": {
        "model_name": EMBEDDING_MODEL,
        "api_base": BASE_URL,
        "api_key": API_KEY,
    }
}


crew = Crew(
    agents=[
        researcher,
        coder,
        reviewer
    ],
    tasks=[
        research_task,
        coding_task,
        review_task
    ],
    process=Process.hierarchical,
    manager_llm=manager_llm,
    memory=True,
    embedder=embedder_config,
    verbose=True
)


memory_crew = Crew(
    agents=[researcher],
    tasks=[memory_task],
    memory=True,
    embedder=embedder_config,
    verbose=True
)