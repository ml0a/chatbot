# Learning guide: understand the agent, do not just run it

## The central idea

A tool-using agent is a loop. The model receives messages and tool descriptions. It can either produce a final answer or request one or more tools. LangChain executes those tools, appends their results to the message state, and calls the model again. The loop ends when the model returns a normal answer instead of another tool call.

## Where each concept lives in this repository

| Concept | File | What to inspect |
|---|---|---|
| Agent construction | `agent/builder.py` | `create_agent(...)` arguments |
| System prompt | `agent/prompts.py` | The agent's behavioral instructions |
| Custom tool | `agent/tools.py` | The `@tool` decorator and function schema |
| External tool | `agent/builder.py` | `TavilySearch` added to the tool list |
| Streaming | `agent/streaming.py` | The `messages` and `updates` event handlers |
| Short-term memory | `agent/builder.py` | `InMemorySaver()` |
| Conversation identity | `streamlit_app.py` | A unique `thread_id` reused across turns |
| State inspection | `streamlit_app.py` | `agent.get_state(config)` |

## Follow the lifecycle of a tool call

Ask: `Calculate (18 * 7) / 3`.

1. Streamlit passes a new Human message to `agent.stream(...)`.
2. The model node receives the current thread's messages and tool schemas.
3. The model returns an AI message containing a `tool_calls` entry for `calculate_expression`.
4. The tools node invokes the Python function.
5. LangChain adds a Tool message containing the tool result.
6. The model receives that result and produces a final AI message.
7. The checkpointer stores the resulting messages under the conversation's `thread_id`.

Inspect the corresponding messages in the **Agent inspector** tab.

## Understand streaming modes

- `messages` is useful for token-level or message-chunk streaming.
- `updates` is useful for following graph-node state changes, including the model asking for a tool and the tools node returning a result.
- `values` emits a fuller state snapshot after each step. Try it in a separate small experiment to understand the difference.

## Understand memory versus UI history

The UI chat list is not the agent's memory. Streamlit redraws the page after interactions, so `st.session_state` keeps the visible chat. LangGraph's checkpointer stores the state the agent actually receives on the next turn. The `thread_id` connects multiple turns to the same saved state.

## Suggested experiments

- Remove Tavily from the tool list and notice how tool availability changes.
- Give Tavily a more restrictive description or search configuration and observe tool selection.
- Add a tool that returns a fixed educational explanation, then inspect its ToolMessage.
- Print or inspect stream event types before rendering them.
- Start two threads and verify that their message histories remain separate.
- Replace the in-memory checkpointer only after you understand the current behavior.
