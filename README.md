# Agentic Knowledge Assistant

An end-to-end GenAI proof of concept demonstrating Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), LangChain, LangGraph and Model Context Protocol (MCP).

The application acts as an enterprise knowledge assistant that autonomously retrieves company policies, accesses structured employee information, maintains conversational context and generates grounded responses using multiple data sources.

## 1. Project Objectives

- Understand LLM fundamentals, tokenization, conversation management and API integration.
- Implement Retrieval-Augmented Generation from scratch.
- Build reusable RAG components using LangChain.
- Implement agentic workflows using LangGraph.
- Develop MCP servers and clients.
- Integrate local RAG and MCP tools into a unified intelligent agent.
- Demonstrate an end-to-end enterprise GenAI use case.

## 2. Business Use Case

The application represents an enterprise knowledge assistant for a fictional organization, **Nexora Technologies**.

### Unstructured Knowledge

Company documents containing annual leave and sick leave policies, remote work policies, expense reimbursement policies and other company knowledge.

### Structured Business Information

Employee records exposed through an MCP server, including employee details, department, designation, location, annual leave entitlement, used leave and remaining leave balance.

The assistant can combine both categories to answer complex business questions. All employee information and company policies used in this POC are demonstration data.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Application development |
| OpenAI API | LLM generation and embeddings |
| gpt-6-luna | Configured generation model |
| text-embedding-3-small | Text embeddings |
| LangChain | RAG pipelines, models, chains and tools |
| LangGraph | Stateful agentic workflow orchestration |
| ChromaDB | Persistent vector database |
| Pydantic | Structured output validation |
| MCP Python SDK | MCP server and client implementation |
| LangChain MCP Adapters | MCP and LangGraph integration |
| uv | Dependency and virtual environment management |
| Git | Version control |

### Verified Dependency Versions

| Dependency | Version |
|---|---|
| langchain | 1.7.1 |
| langchain-core | 1.9.7 |
| langchain-openai | 1.8.11 |
| langchain-chroma | 1.2.0 |
| langgraph | 1.3.6 |
| chromadb | 1.5.9 |
| openai | 3.76.1 |
| mcp | 1.30.0 |
| langchain-mcp-adapters | 0.3.2 |

The complete dependency configuration is maintained in `pyproject.toml` and `uv.lock`.

## 4. System Architecture

```mermaid
flowchart TD
    U[User / CLI] --> A[LangGraph Agent]
    A --> L[OpenAI LLM]
    L --> C{Tool calls required?}
    C -->|No| R[Final Response]
    C -->|Yes| T[ToolNode]
    T --> K[Company Knowledge Search]
    T --> E[Get Employee Details]
    T --> B[Get Leave Balance]
    K --> RET[LangChain Retriever]
    RET --> V[(ChromaDB)]
    RET --> EMB[OpenAI Embeddings]
    E --> MCP[MCP Adapter / Client]
    B --> MCP
    MCP -->|stdio| S[MCP Server]
    S --> D[(Employee Demo Data)]
    K --> M[Tool Results]
    E --> M
    B --> M
    M --> A
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| LLM | Understand questions, request tools and generate responses |
| RAG | Retrieve relevant information from company documents |
| LangChain | Provide reusable models, retrievers, chains and tools |
| LangGraph | Manage workflow execution, state and conditional routing |
| ToolNode | Automatically execute requested tools |
| MCP | Standardize external tool discovery and invocation |
| ChromaDB | Store and retrieve document embeddings |

## 5. Project Structure

Key implemented modules:

```text
agentic-knowledge-assistant/
├── src/
│   └── agentic_knowledge_assistant/
│       ├── chatbot.py
│       ├── rag/                     # Custom RAG implementation
│       ├── langchain_rag/
│       │   ├── config.py
│       │   ├── models.py
│       │   ├── documents.py
│       │   ├── vector_store.py
│       │   ├── ingest.py
│       │   ├── retriever.py
│       │   ├── schemas.py
│       │   ├── chains.py
│       │   ├── tools.py
│       │   ├── pipeline.py
│       │   └── chat.py
│       └── langgraph_agent/
│           ├── __init__.py
│           ├── graph.py
│           ├── chat.py
│           ├── mcp_server.py
│           ├── mcp_client.py
│           └── mcp_tools.py
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

Earlier implementations are intentionally preserved to demonstrate the progression from basic LLM integration to a complete agentic application.

## 6. Implementation Milestones

### Step 1 — LLM Fundamentals and Environment Setup

Implemented a conversational chatbot using the OpenAI API.

Key concepts and capabilities:

- Autoregressive language models, tokenization and token management.
- System, user and assistant messages.
- Conversation history and context management.
- Generation parameters.
- Token usage and cost tracking.
- API error handling and local CLI command handling.
- Environment variable and API credential management.

Run:

```bash
uv run python -m agentic_knowledge_assistant.chatbot
```

### Step 2 — RAG Fundamentals and Custom Implementation

Implemented a custom Retrieval-Augmented Generation pipeline without relying on LangChain for the core retrieval workflow.

Key concepts and capabilities:

- Document loading, text preprocessing, chunking and overlap.
- Embedding generation and vector representations.
- Cosine similarity, Top-K retrieval and minimum similarity thresholds.
- Context augmentation and grounded response generation.
- Source citations and insufficient-context handling.

Run the document retrieval demonstration:

```bash
uv run python -m agentic_knowledge_assistant.rag.retriever
```

This implementation provides a foundation for understanding how higher-level RAG frameworks work internally.

### Step 3 — LangChain Fundamentals and RAG Implementation

Reimplemented the RAG workflow using modular LangChain components.

Key capabilities:

- LangChain chat model and embedding integration.
- Persistent Chroma vector storage, document ingestion and retrieval.
- LangChain Expression Language (LCEL) and prompt templates.
- Pydantic structured outputs.
- Conversational query rewriting.
- Grounded responses and document citations.
- Conversation history management and generation token statistics.
- Manual LLM tool calling lifecycle.
- Reusable company knowledge search tool.

#### RAG Configuration

| Parameter | Value |
|---|---|
| Embedding model | text-embedding-3-small |
| Embedding dimensions | 1536 |
| Vector database | ChromaDB |
| Similarity metric | Cosine similarity |
| Top-K | 3 |
| Minimum similarity | 0.3 |
| Indexed demonstration documents | 5 |
| Indexed chunks | 5 |

#### Document Ingestion

```bash
uv run python -m agentic_knowledge_assistant.langchain_rag.ingest
```

#### LangChain RAG Chatbot

```bash
uv run python -m agentic_knowledge_assistant.langchain_rag.chat
```

### Step 4 — LangGraph, Agentic Workflows and MCP

Extended the LangChain RAG implementation into a stateful, tool-enabled agent using LangGraph.

Key concepts and capabilities:

- Graph-based execution, graph state and message reducers.
- Nodes and edges, START and END nodes, conditional routing.
- Agentic RAG and automated tool execution using ToolNode.
- Multiple calls to the same tool and calls to multiple distinct tools.
- Conversational context and follow-up questions.
- Graph recursion limits and asynchronous execution.
- MCP server and client implementation.
- Dynamic MCP tool discovery and MCP stdio transport.
- LangChain MCP adapter integration.
- Combined RAG and MCP execution.

## 7. LangGraph Workflow

```mermaid
flowchart TD
    START([START]) --> Agent[Agent Node]
    Agent --> Decision{Tool calls present?}
    Decision -->|Yes| Tools[ToolNode]
    Tools --> Agent
    Decision -->|No| END([END])
```

### Execution Flow

1. The user submits a question.
2. The agent node invokes the LLM with conversation history and available tool definitions.
3. The LLM decides whether external information is required.
4. Conditional routing examines the LLM response.
5. If tool calls are present, ToolNode executes the requested tools.
6. Tool results are merged into the graph state.
7. The agent node invokes the LLM again.
8. The LLM either requests additional tools or generates a final response.
9. Graph execution terminates when no further tool calls are required.

### State Management

The implementation uses LangGraph's `MessagesState` and built-in `add_messages` reducer. The state contains human messages, AI messages, tool call requests and tool result messages.

The reducer merges new messages into the existing state, allowing subsequent nodes to access previous interactions. Conversation history is maintained across CLI interactions in memory. Durable checkpoint persistence is not currently implemented.

## 8. Available Agent Tools

| Tool | Type | Purpose |
|---|---|---|
| search_company_knowledge | Local LangChain tool | Retrieve relevant company documents |
| get_employee_details | MCP tool | Retrieve employee information |
| get_leave_balance | MCP tool | Retrieve employee leave balance |

### search_company_knowledge

Searches the persistent Chroma vector database using semantic similarity.

Input:

```json
{
  "query": "What is the annual leave policy?"
}
```

Returns relevant company document content with source identifiers.

### get_employee_details

Retrieves employee name, department, designation and location.

Input:

```json
{
  "employee_id": "EMP001"
}
```

Example response:

```json
{
  "found": true,
  "employee_id": "EMP001",
  "name": "Aarav Sharma",
  "department": "Engineering",
  "designation": "Software Engineer",
  "location": "Delhi"
}
```

### get_leave_balance

Returns employee annual leave entitlement, used leave and remaining leave.

Input:

```json
{
  "employee_id": "EMP001"
}
```

Example response:

```json
{
  "found": true,
  "employee_id": "EMP001",
  "annual_leave_entitlement": 24,
  "annual_leave_used": 8,
  "annual_leave_remaining": 16
}
```

Unknown employee IDs are handled gracefully without fabricating employee information.

## 9. MCP Architecture

The application implements a local MCP server using the MCP Python SDK and FastMCP.

```mermaid
sequenceDiagram
    participant A as LangGraph Agent
    participant C as MCP Adapter / Client
    participant S as MCP Server
    participant D as Employee Data
    A->>C: Discover available MCP tools
    C->>S: Initialize and list tools
    S-->>C: Tool definitions
    C-->>A: LangChain-compatible tools
    A->>C: Invoke employee tool
    C->>S: MCP tool call
    S->>D: Retrieve employee information
    D-->>S: Employee record
    S-->>C: Tool result
    C-->>A: LangChain tool result
```

### MCP Server

Implemented in `mcp_server.py`.

Responsibilities:

- Register employee tools using FastMCP decorators.
- Generate tool schemas from Python function definitions.
- Expose tools through MCP.
- Validate employee identifiers and retrieve fictional employee records.
- Calculate remaining leave balance and return structured results.

### Standalone MCP Client

Implemented in `mcp_client.py`.

Responsibilities:

- Launch the MCP server subprocess.
- Initialize an MCP session.
- Discover available tools.
- Execute tools by name and receive tool results.
- Close the session.

The standalone client demonstrates MCP communication without requiring an LLM or OpenAI API calls.

```bash
uv run python -m agentic_knowledge_assistant.langgraph_agent.mcp_client
```

### LangChain MCP Adapter

Implemented in `mcp_tools.py`. Uses `MultiServerMCPClient` to dynamically discover MCP tools and expose them as LangChain-compatible tool wrappers.

Run the discovery test:

```bash
uv run python -m agentic_knowledge_assistant.langgraph_agent.mcp_tools
```

Expected result (abbreviated):

```text
Discovered LangChain-compatible MCP tools:

Tool: get_employee_details
Tool: get_leave_balance

Total MCP tools: 2

MCP tool discovery successful
```

## 10. Installation and Setup

### Prerequisites

- Python 3.12, uv and Git.
- OpenAI API credentials.
- Access to the configured generation and embedding models.

### Clone the Repository

```bash
git clone <repository-url>
cd agentic-knowledge-assistant
```

### Install Dependencies

```bash
uv sync
```

### Configure Environment Variables

Create a `.env` file in the repository root containing the required application configuration. At minimum, configure the OpenAI API key:

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

Use the generation and embedding model settings defined by the application configuration. Never commit actual API keys or credentials to version control.

### Prepare the Vector Database

```bash
uv run python -m agentic_knowledge_assistant.langchain_rag.ingest
```

### Run the Integrated Agent

```bash
uv run python -m agentic_knowledge_assistant.langgraph_agent.chat
```

Expected startup output (excluding framework logs):

```text
Discovering MCP tools...

Discovered 2 MCP tools:
  - get_employee_details
  - get_leave_balance

Total available tools: 3

LangGraph Agentic Knowledge Assistant
Type /help for available commands.

You:
```

## 11. CLI Commands

| Command | Description |
|---|---|
| /help | Display available commands |
| /debug | Toggle graph execution debugging |
| /reset | Clear conversation history |
| /exit | Exit the application |

Debug mode displays requested tool names, tool arguments, executed tools, tool results, number of generation LLM calls and number of tool executions.

## 12. Demonstration Scenarios

### Scenario 1 — Direct LLM Response

Question:

```text
Hello!
```

Expected behaviour: respond directly with one LLM invocation and no tool executions.

### Scenario 2 — Company Knowledge Retrieval

Question:

```text
How many annual leave days are employees entitled to?
```

Expected response: Employees are entitled to 24 annual leave days per calendar year, with a citation to the company leave policy.

Tool: `search_company_knowledge`.

### Scenario 3 — Conversational Follow-Up

Question:

```text
Can I carry forward unused days?
```

Expected response: Employees can carry forward up to 10 unused annual leave days into the next calendar year. The agent uses conversation history to understand the context.

### Scenario 4 — Multiple Executions of the Same Tool

Question:

```text
Compare the company's annual leave and remote work policies.
```

Observed behaviour:

- The LLM requested the company knowledge search tool twice, with different search queries.
- The agent combined both document results and included citations from both policies.

This demonstrates autonomous query decomposition and multiple executions of a single registered tool.

### Scenario 5 — MCP Employee Information

Question:

```text
What are the employee details for EMP001?
```

Expected response: Aarav Sharma is a Software Engineer in the Engineering department, located in Delhi.

Tool: `get_employee_details`.

### Scenario 6 — MCP Leave Balance

Question:

```text
How many annual leave days does EMP002 have remaining?
```

Expected response: EMP002 has 12 annual leave days remaining out of an entitlement of 24 days.

Tool: `get_leave_balance`.

### Scenario 7 — Combined RAG and MCP

Question:

```text
Compare EMP001's remaining annual leave with the company's
annual leave and carry-forward policy.
```

Observed tool calls:

```text
get_leave_balance
search_company_knowledge
```

| Information | Value | Source |
|---|---|---|
| Annual leave entitlement | 24 days | MCP and company policy |
| Leave used | 8 days | MCP |
| Leave remaining | 16 days | MCP |
| Carry-forward limit | 10 days | Company policy |

Observed final response: EMP001 has 16 annual leave days remaining. The company permits carrying forward a maximum of 10 unused days into the next calendar year. If all 16 days remain unused, up to 10 could be carried forward. The available policy does not specify the treatment of the remaining six days.

Observed execution statistics:

```text
LLM calls: 2
Tool executions: 2
Distinct tools executed: 2
```

This scenario demonstrates the complete integration of LLMs, RAG, LangChain, LangGraph and MCP.

### Scenario 8 — Unknown Employee

Question:

```text
What is the leave balance for EMP999?
```

Expected behaviour: The assistant reports that the employee was not found instead of inventing information.

### Scenario 9 — Missing Employee Identifier

Reset the conversation:

```text
/reset
```

Ask:

```text
How many leave days do I personally have remaining?
```

Expected behaviour: The assistant requests the employee ID before attempting to retrieve the personal leave balance.

### Scenario 10 — Insufficient Knowledge

Question:

```text
What is the company's international relocation allowance?
```

Expected behaviour: The assistant acknowledges that the available documents do not provide sufficient information instead of fabricating a policy.

## 13. Demonstration Employee Records

| Field | EMP001 | EMP002 |
|---|---|---|
| Name | Aarav Sharma | Priya Mehta |
| Department | Engineering | Human Resources |
| Designation | Software Engineer | HR Manager |
| Location | Delhi | Mumbai |
| Annual leave entitlement | 24 | 24 |
| Annual leave used | 8 | 12 |
| Annual leave remaining | 16 | 12 |

These are fictional records maintained in memory by the MCP server.

## 14. Conventional RAG vs Agentic RAG

| Conventional RAG | Agentic RAG |
|---|---|
| Application-defined retrieval flow | LLM-driven tool selection |
| Predetermined retrieval steps | Dynamic retrieval when required |
| Explicit query rewriting pipeline | Agent can generate contextual search arguments |
| Fixed execution sequence | Conditional and iterative execution |
| Manual tool calling | Automated execution through ToolNode |
| Primarily document knowledge | Document and structured business information |

Both implementations are preserved in the repository for learning, comparison and demonstration.

## 15. Testing and Validation

The implementation has been validated using actual terminal execution and functional acceptance scenarios.

| Milestone | Tests Passed |
|---|---|
| LangGraph Agentic RAG | 6/6 |
| MCP Server and Client | 8/8 |
| LangGraph and MCP Integration | 8/8 |
| Total | 22/22 |

Additional checks completed:

- Graph compilation.
- MCP dependency import validation.
- MCP adapter tool discovery.
- Existing LangChain RAG functionality within the integrated agent.
- Clean CLI response formatting.
- Conversation reset and missing employee ID handling.

These results represent functional acceptance testing of the POC. They are not a substitute for comprehensive automated regression testing or production security testing.

## 16. Security and Responsible AI Considerations

The implementation incorporates the following basic safeguards:

- API credential management through environment variables.
- Prompt instructions to avoid fabricated company policies and employee information.
- Document source citations and insufficient-context handling.
- Unknown employee validation and missing parameter clarification.
- Instructions to treat retrieved documents and tool results as data rather than executable instructions.
- Graph recursion limits to bound execution loops.
- Read-only MCP demonstration tools.

The POC does not currently implement production-grade authentication, authorization, access control or robust prompt injection protection.

## 17. Current Limitations and Future Enhancements

The core technical integration is implemented and functionally verified.

Planned enhancements include:

- Unified graphical user interface.
- Automated RAG evaluation and comprehensive regression testing.
- Strict citation validation.
- Complete integrated token and cost tracking.
- Statistics preservation after conversation reset.
- Incremental document indexing.
- Durable conversation persistence using LangGraph checkpointers.
- Production-grade authentication and authorization.
- Integration with real enterprise databases and APIs.
- Enhanced observability and tracing.
- Deployment configuration and operational documentation.

## 18. Learning Outcomes

| Area | Practical Experience |
|---|---|
| LLM fundamentals | Prompting, messages, tokenization and API integration |
| RAG | Chunking, embeddings, similarity search and grounded generation |
| LangChain | Models, LCEL, retrievers, structured outputs and tools |
| LangGraph | State, reducers, nodes, conditional routing and agentic execution |
| MCP | Server, client, transport, discovery and tool invocation |
| Agentic AI | Autonomous tool selection and multi-tool orchestration |
| Software engineering | Modular design, dependency management, debugging and Git |

## 19. Development Roadmap

| Milestone | Scope | Status |
|---|---|---|
| Step 1 | LLM Fundamentals and Environment Setup | Completed |
| Step 2 | RAG Fundamentals and Custom Implementation | Core implementation completed |
| Step 3 | LangChain and RAG Implementation | Core implementation completed |
| Step 4 | LangGraph, Agentic Workflows and MCP | Core implementation verified |
| Step 5 | Final Integrated POC and Professional Demonstration | Planned |

The remaining learning assessments, comprehensive evaluation and final presentation activities will be completed as part of the concluding milestones.

## 20. Version History

| Version | Milestone |
|---|---|
| v0.2.0 | Custom RAG implementation |
| v0.3.0 | LangChain RAG implementation milestone (tag not yet confirmed) |
| v0.4.0 | LangGraph Agentic RAG and MCP integration milestone (planned tag) |

## 21. References

- [OpenAI API Documentation](https://platform.openai.com/docs)
- [LangChain Documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
- [LangChain MCP Adapters](https://github.com/langchain-ai/langchain-mcp-adapters)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [uv Documentation](https://docs.astral.sh/uv/)

---

**Agentic Knowledge Assistant — A hands-on enterprise GenAI proof of concept demonstrating the evolution from basic LLM applications to RAG-powered, tool-enabled intelligent agents.**
