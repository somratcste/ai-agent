from llm import call_llm
from logger import logger


def research(task):

    logger.info("Research Agent started")

    prompt = f"""
You are a Research Agent.

Your job is to research the following task.

Task:
{task}

Provide:

1. Important concepts
2. Key facts
3. Relevant examples

Keep the response concise and useful
for another AI agent.
"""

    return call_llm(
        [
            {
                "role": "user",
                "content": prompt
            }
        ]
    )