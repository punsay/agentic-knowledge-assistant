
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_MODULE = (
    "agentic_knowledge_assistant.langgraph_agent.mcp_server"
)


async def main():

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", SERVER_MODULE],
    )

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            # 1. Initialize MCP connection
            await session.initialize()

            print("MCP connection initialized")

            # 2. Discover available tools
            response = await session.list_tools()

            print("\nAvailable MCP tools:")

            for tool in response.tools:
                print(f"- {tool.name}")
                print(f"  Description: {tool.description}")

            # 3. Execute employee details tool
            result = await session.call_tool(
                "get_employee_details",
                arguments={"employee_id": "EMP001"},
            )

            print("\nEmployee details:")

            for block in result.content:
                if block.type == "text":
                    print(block.text)

            assert not result.isError

            # 4. Execute leave balance tool
            result = await session.call_tool(
                "get_leave_balance",
                arguments={"employee_id": "EMP001"},
            )

            print("\nLeave balance:")

            for block in result.content:
                if block.type == "text":
                    print(block.text)

            assert not result.isError

            # 5. Test unknown employee
            result = await session.call_tool(
                "get_employee_details",
                arguments={"employee_id": "EMP999"},
            )

            print("\nUnknown employee test:")

            for block in result.content:
                if block.type == "text":
                    print(block.text)

            assert not result.isError

    print("\nMCP connection closed")


if __name__ == "__main__":
    asyncio.run(main())
