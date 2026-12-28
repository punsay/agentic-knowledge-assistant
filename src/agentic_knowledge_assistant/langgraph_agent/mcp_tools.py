
import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient


SERVER_MODULE = (
    "agentic_knowledge_assistant.langgraph_agent.mcp_server"
)


async def load_mcp_tools():

    client = MultiServerMCPClient(
        {
            "company_services": {
                "command": sys.executable,
                "args": ["-m", SERVER_MODULE],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()

    return tools


async def main():

    tools = await load_mcp_tools()

    print("Discovered LangChain-compatible MCP tools:")

    for tool in tools:
        print(f"\nTool: {tool.name}")
        print(f"Description: {tool.description}")

    print(f"\nTotal MCP tools: {len(tools)}")

    assert len(tools) == 2

    tool_names = {tool.name for tool in tools}

    assert tool_names == {
        "get_employee_details",
        "get_leave_balance",
    }

    print("MCP tool discovery successful")


if __name__ == "__main__":
    asyncio.run(main())
