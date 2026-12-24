# Programming & AI Research Agent

A small educational project for learning how a LangChain agent is constructed and managed. It uses a Streamlit chat interface and deliberately exposes the agent's execution trace and internal message state.

## What you will learn

- `create_agent`: create an agent from a chat model, tools, and a system prompt.
- Messages: inspect user, AI, and tool messages (`HumanMessage`, `AIMessage`, `ToolMessage`).
- Tools: create a custom tool with `@tool` and integrate Tavily Search.
- Tool calling: observe the model request a tool, the tool execute, and the result return as a `ToolMessage`.
- Streaming: combine `messages` and `updates` stream modes.
- Memory/state: use `InMemorySaver` and `thread_id` for per-conversation short-term memory.
- Streamlit: render a chat interface, stream response chunks, and inspect agent state.

## Architecture

```text
streamlit_app.py
      |
      v
agent/builder.py --------------------------+
      |                                     |
      +--> ChatOpenAI                       |
      +--> calculate_expression (@tool)     |
      +--> TavilySearch (optional)          |
      +--> SYSTEM_PROMPT                    |
      +--> InMemorySaver (checkpointer) <---+
      |
      v
create_agent(...)
      |
      +--> model node --> tool call --> tools node --> model node --> final answer
      |
      +--> .stream(stream_mode=["messages", "updates"], version="v2")
                    |
                    v
             Streamlit UI + execution trace + state inspector
```

### Why the project uses two memory mechanisms

- `st.session_state` is used by Streamlit to redraw the visible chat history after a rerun.
- `InMemorySaver` is LangGraph's checkpointer. It stores the actual agent state, including tool messages, under a `thread_id`.

Reusing a `thread_id` continues the same conversation. A new thread ID starts a new conversation. `InMemorySaver` is intentionally temporary: memory is lost when the Python process stops. Use a persistent checkpointer (for example, a SQLite or PostgreSQL-backed checkpointer) only after you understand this in-memory version.

## Requirements

- Python 3.11 or newer
- An OpenAI API key
- A Tavily API key for web search (optional; the calculator tool still works without it)

## Installation

### 1. Create and activate a virtual environment

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure API keys

Copy `.env.example` to `.env`, then fill in the keys:

```env
OPENAI_API_KEY=...
TAVILY_API_KEY=...
OPENAI_MODEL=gpt-6.1-sol
```

- OpenAI API keys: https://platform.openai.com/api-keys
- Tavily API keys: https://app.tavily.com/

`TAVILY_API_KEY` is optional. Without it, the agent starts with only the calculator tool and web search is disabled. `OPENAI_MODEL` must be a model name enabled for your OpenAI account; change it in `.env` if needed.

Do not commit `.env` or publish API keys.

### 4. Run the app

From the project directory:

```bash
streamlit run streamlit_app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Try these questions

1. `Explain the difference between an AIMessage and a ToolMessage.`
2. `Calculate (128 * 32) / 8.`
3. `Search the official LangChain documentation for the current create_agent API.`
4. `What did I ask you in my previous message?`
5. `Explain the sequence of events when an agent calls a tool.`

To test memory, ask the agent to remember a harmless fact, then ask a follow-up question in the same conversation. Click **New conversation** and ask again: the new thread should not have the old thread's context.

## How streaming is implemented

The app calls:

```python
agent.stream(
    {"messages": [{"role": "user", "content": user_text}]},
    config={"configurable": {"thread_id": thread_id}},
    stream_mode=["messages", "updates"],
    version="v2",
)
```

- `messages` provides model message chunks. The UI renders user-facing answer text incrementally.
- `updates` provides node-level state changes. The app inspects these updates to display tool-call requests and tool results.

The app does not expose hidden model reasoning. It exposes operational events such as tool names, tool arguments, and tool results.

## Project structure

```text
programming_ai_agent/
├── agent/
│   ├── __init__.py
│   ├── builder.py       # model + tools + create_agent + checkpointer
│   ├── prompts.py       # agent system prompt
│   ├── streaming.py     # messages/updates stream processing
│   └── tools.py         # custom safe calculator tool
├── tests/
│   └── test_tools.py
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── streamlit_app.py     # Streamlit chat UI and agent inspector
```

## Run tests

```bash
pytest -q
```

The calculator tests do not require API keys or network access.

## Suggested learning exercises

1. **Inspect messages:** ask a question that does not need a tool. Inspect the state and identify the HumanMessage and final AIMessage.
2. **Inspect tool calling:** ask for a calculation. Find the AIMessage containing `tool_calls`, then the ToolMessage containing the result, and then the final AIMessage.
3. **Compare stream modes:** temporarily change `stream_mode` to only `"messages"`, then only `"updates"`. Observe what information disappears from the UI.
4. **Add a tool:** create a small `@tool` function in `agent/tools.py`, add it to `tools` in `agent/builder.py`, and test whether the model selects it correctly.
5. **Change the prompt:** update `SYSTEM_PROMPT` and observe how tool-selection behavior changes.
6. **Add persistent memory:** after understanding `InMemorySaver`, replace it with a persistent checkpointer and verify that threads survive an application restart.

## Troubleshooting

- **Missing `OPENAI_API_KEY`:** verify that `.env` exists in the project root and contains a valid key.
- **Authentication or model error:** verify the key and set `OPENAI_MODEL` to a model available to your account.
- **Web search unavailable:** verify `TAVILY_API_KEY`. The app will still work without web search if the key is omitted.
- **Dependency conflicts:** create a fresh virtual environment and reinstall `requirements.txt`.


## Official documentation

- LangChain agents and `create_agent`: https://docs.langchain.com/oss/python/langchain/agents
- LangChain tools and `@tool`: https://docs.langchain.com/oss/python/langchain/tools
- LangChain short-term memory and checkpointers: https://docs.langchain.com/oss/python/langchain/short-term-memory
- LangChain Tavily search tool: https://docs.langchain.com/oss/python/integrations/tools/tavily_search
- Streamlit `st.write_stream`: https://docs.streamlit.io/develop/api-reference/write-magic/st.write_stream
- Streamlit chat elements: https://docs.streamlit.io/develop/api-reference/chat
