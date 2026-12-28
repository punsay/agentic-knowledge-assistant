
import asyncio

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from agentic_knowledge_assistant.langgraph_agent.mcp_tools import (
    load_mcp_tools,
)

from agentic_knowledge_assistant.langgraph_agent.graph import (
    build_graph,
)


HELP_TEXT = """
Available commands:

/help   - Show available commands
/debug  - Toggle execution debugging
/reset  - Clear conversation history
/exit   - Exit the application
"""

def extract_response_text(message):
    content = message.content

    if isinstance(content, str):
        return content

    text_parts = []

    if isinstance(content, list):
        for block in content:

            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

    return "\n".join(text_parts)


def print_debug(messages):
    print("\n--- Graph Execution Details ---")

    llm_calls = 0
    tool_calls = 0

    for message in messages:
        if isinstance(message, AIMessage):
            llm_calls += 1

            for call in message.tool_calls:
                print(f"Tool requested: {call['name']}")
                print(f"Arguments: {call['args']}")

        elif isinstance(message, ToolMessage):
            tool_calls += 1

            print(f"Tool executed: {message.name}")
            print(f"Tool result: {str(message.content)[:500]}")

    print(f"LLM calls: {llm_calls}")
    print(f"Tool executions: {tool_calls}")
    print("--- End Debug Details ---\n")


async def run_chat(graph):
    messages = []
    debug = False

    print("LangGraph Agentic Knowledge Assistant")
    print("Type /help for available commands.")

    while True:
        try:
            question = (
                await asyncio.to_thread(input, "\nYou: ")
            ).strip()

            if not question:
                continue

            if question == "/exit":
                print("Goodbye!")
                break

            if question == "/help":
                print(HELP_TEXT)
                continue

            if question == "/debug":
                debug = not debug
                print(f"Debug mode: {'ON' if debug else 'OFF'}")
                continue

            if question == "/reset":
                messages = []
                print("Conversation history cleared.")
                continue

            if question.startswith("/"):
                print("Unknown command. Type /help.")
                continue

            previous_count = len(messages)

            result = await graph.ainvoke(
                {
                    "messages": [
                        *messages,
                        HumanMessage(content=question),
                    ]
                },
                config={"recursion_limit": 12},
            )

            messages = result["messages"]

            print("\nAssistant:")
            print(extract_response_text(messages[-1]))

            if debug:
                print_debug(messages[previous_count:])

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        except Exception as exc:
            print(f"\nError: {type(exc).__name__}: {exc}")



async def main():

    print("Discovering MCP tools...")

    mcp_tools = await load_mcp_tools()

    print(f"Discovered {len(mcp_tools)} MCP tools:")

    for tool in mcp_tools:
        print(f"  - {tool.name}")

    graph = build_graph(
        additional_tools=mcp_tools
    )

    print(f"Total available tools: {1 + len(mcp_tools)}")
    print()

    await run_chat(graph)



if __name__ == "__main__":
    asyncio.run(main())
