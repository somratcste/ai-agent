from pathlib import Path
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient


SERVER_PATH = Path(__file__).resolve().parent.parent / "server.py"

client = MultiServerMCPClient(
    {
        "time_server": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [
                str(SERVER_PATH)
            ]
        }
    }
)