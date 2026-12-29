import json

from llm import call_llm
from logger import logger


def review(
        task,
        code
):

    logger.info("Reviewer Agent started")

    prompt = f"""
You are a Reviewer Agent.

Review the following Python solution.

Task:
{task}

Solution:
{code}

Check:

1. Correctness
2. Python syntax
3. Logic
4. Missing issues
5. Possible improvements

Return ONLY valid JSON.

Use exactly this format:

{{
    "status": "approved",
    "feedback": "The solution is correct."
}}

OR:

{{
    "status": "needs_revision",
    "feedback": "Explain what needs to be changed."
}}

Use "approved" only when the solution
is acceptable.

Use "needs_revision" when the solution
requires a correction.
"""

    result = call_llm(
        [
            {
                "role": "user",
                "content": prompt
            }
        ]
    ).strip()

    if result.startswith("```"):
        result = result.strip("`")
        if result.startswith("json"):
            result = result[4:]
        result = result.strip()

    return json.loads(result)