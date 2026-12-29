from llm import call_llm
from logger import logger


def write_code(
        task,
        research,
        feedback=""
):

    logger.info("Coding Agent started")

    prompt = f"""
You are a Coding Agent.

Write or revise Python code based on
the task and research.

Task:
{task}

Research:
{research}

Previous Reviewer Feedback:
{feedback}

If reviewer feedback is provided,
correct the identified problems.

Return:

1. Short explanation
2. Complete Python code
"""

    return call_llm(
        [
            {
                "role": "user",
                "content": prompt
            }
        ]
    )