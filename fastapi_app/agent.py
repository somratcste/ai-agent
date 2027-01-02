from langchain.agents import create_agent

from fastapi_app.model import model
from fastapi_app.mcp_tools import client
from fastapi_app.rag_tool import search_knowledge


async def create_agent_instance():

    mcp_tools = await client.get_tools()

    tools = mcp_tools + [
        search_knowledge
    ]

    return create_agent(
        model=model,
        tools=tools
    )