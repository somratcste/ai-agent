import asyncio

from fastapi_app.agent import create_agent_instance
from fastapi_app.evaluation.evaluate import check_tool
from fastapi_app.evaluation.test_cases import test_cases


async def main():
    agent = await create_agent_instance()

    for test_case in test_cases:
        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": test_case["question"]
                    }
                ]
            }
        )

        passed = check_tool(
            result,
            test_case["expected_tool"]
        )

        print(
            test_case["question"]
        )

        print(
            "Expected tool:",
            test_case["expected_tool"]
        )

        print(
            "Tool selection:",
            "PASS" if passed else "FAIL"
        )

        print()


if __name__ == "__main__":
    asyncio.run(main())