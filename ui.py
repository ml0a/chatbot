"""Streamlit UI for the Programming & AI Research Agent."""

from __future__ import annotations

import os
from uuid import uuid4
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from agent.builder import build_agent
from agent.streaming import stream_agent_response


load_dotenv()

st.set_page_config(
    page_title="Programming & AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_streamlit_secrets() -> None:
    """Copy configured Streamlit secrets into environment variables if needed."""
    for key in ("OPENAI_API_KEY", "TAVILY_API_KEY", "OPENAI_MODEL"):
        if os.getenv(key):
            continue
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None
        if value:
            os.environ[key] = str(value)


@st.cache_resource(show_spinner=False)
def get_cached_agent(model_name: str, web_search_enabled: bool) -> Any:
    """Cache the compiled agent so its InMemorySaver survives Streamlit reruns."""
    return build_agent(model_name=model_name, enable_web_search=web_search_enabled)


def message_content(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                value = item.get("text")
                if isinstance(value, str):
                    parts.append(value)
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def render_agent_inspector(agent: Any, thread_id: str) -> None:
    """Show the actual LangGraph state stored by the checkpointer."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = agent.get_state(config)
        values = snapshot.values or {}
        messages = values.get("messages", [])
    except Exception as exc:  # State may not exist before the first message.
        st.info(f"No agent state is available yet: {exc}")
        return

    st.caption(f"Thread ID: `{thread_id}`")
    st.metric("Messages in LangGraph state", len(messages))

    if not messages:
        st.info("Send a message to populate the agent state.")
        return

    for index, message in enumerate(messages):
        message_type = getattr(message, "type", type(message).__name__)
        tool_name = getattr(message, "name", None)
        title = f"{index + 1}. {message_type}" + (f" · {tool_name}" if tool_name else "")
        with st.expander(title):
            st.write("**Content**")
            st.code(message_content(message) or "[No text content]", language="markdown")

            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                st.write("**Tool calls requested by the model**")
                st.json(tool_calls)

            if getattr(message, "tool_call_id", None):
                st.write("**Tool call ID**")
                st.code(message.tool_call_id)

            additional_kwargs = getattr(message, "additional_kwargs", None)
            if additional_kwargs:
                st.write("**Additional message metadata**")
                st.json(additional_kwargs)


def initialise_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid4())
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_trace" not in st.session_state:
        st.session_state.last_trace = []


load_streamlit_secrets()
initialise_session()

st.title("Programming & AI Research Agent")
st.caption(
    "A learning project for understanding LangChain agents, tools, streaming, messages, and state."
)

with st.sidebar:
    st.header("Configuration")
    model_name = os.getenv("OPENAI_MODEL", "gpt-6.1-sol")
    openai_ready = bool(os.getenv("OPENAI_API_KEY"))
    tavily_ready = bool(os.getenv("TAVILY_API_KEY"))

    st.write(f"**Model:** `{model_name}`")
    st.write(
        "OpenAI API: " + ("✅ configured" if openai_ready else "❌ missing OPENAI_API_KEY")
    )
    st.write(
        "Web search: "
        + ("✅ Tavily enabled" if tavily_ready else "⚪ disabled (TAVILY_API_KEY missing)")
    )
    st.divider()
    st.subheader("What this app demonstrates")
    st.markdown(
        "- `create_agent` — agent construction\n"
        "- `@tool` — custom calculator tool\n"
        "- `TavilySearch` — web-search integration\n"
        "- `stream_mode=[messages, updates]` — token and step streaming\n"
        "- `InMemorySaver` + `thread_id` — short-term memory\n"
        "- Agent state inspector — inspect actual messages and tool calls"
    )
    st.divider()
    if st.button("＋ New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid4())
        st.session_state.chat_history = []
        st.session_state.last_trace = []
        st.rerun()
    st.caption("Memory is per conversation thread and is cleared when the Python process restarts.")

if not openai_ready:
    st.error("OPENAI_API_KEY is not configured.")
    st.markdown(
        "Create a `.env` file from `.env.example`, add your OpenAI API key, then restart Streamlit."
    )
    st.stop()

try:
    agent = get_cached_agent(model_name=model_name, web_search_enabled=tavily_ready)
except Exception as exc:
    st.error(f"Could not initialise the agent: {exc}")
    st.stop()

chat_tab, inspector_tab, guide_tab = st.tabs(
    ["Chat", "Agent inspector", "Learning notes"]
)

with chat_tab:
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    prompt = st.chat_input("Ask a programming or AI question...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        trace_events: list[str] = []
        with st.chat_message("assistant"):
            status = st.status("Agent is working...", expanded=False)

            def on_trace(event_text: str) -> None:
                trace_events.append(event_text)
                short_label = event_text.split("\n", maxsplit=1)[0]
                status.update(label=short_label[:120], state="running", expanded=False)

            try:
                answer = st.write_stream(
                    stream_agent_response(
                        agent=agent,
                        user_text=prompt,
                        thread_id=st.session_state.thread_id,
                        on_trace=on_trace,
                    )
                )
                if not isinstance(answer, str):
                    answer = str(answer)

                # In unusual provider/stream cases, read the last AI message from
                # the checkpoint as a fallback for the displayed answer.
                if not answer.strip():
                    state = agent.get_state(
                        {"configurable": {"thread_id": st.session_state.thread_id}}
                    )
                    state_messages = (state.values or {}).get("messages", [])
                    if state_messages:
                        last_message = state_messages[-1]
                        answer = message_content(last_message)
                        st.markdown(answer)

                status.update(label="Agent run completed", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Agent run failed", state="error", expanded=True)
                st.error(f"Agent error: {exc}")
                answer = "I couldn't complete this request. Check the API keys, model name, and connection, then try again."

        if answer.strip():
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.session_state.last_trace = trace_events

        if trace_events:
            with st.expander("Execution trace — tool and node events", expanded=False):
                for trace_event in trace_events:
                    st.markdown(f"- {trace_event}")

with inspector_tab:
    st.subheader("LangGraph state for the current thread")
    st.markdown(
        "This is the state held by the checkpointer, not just the messages rendered by Streamlit. "
        "You can inspect `AIMessage`, `ToolMessage`, tool-call arguments, and tool results."
    )
    render_agent_inspector(agent, st.session_state.thread_id)

    if st.session_state.last_trace:
        st.subheader("Last run execution trace")
        for trace_event in st.session_state.last_trace:
            st.markdown(f"- {trace_event}")

with guide_tab:
    st.subheader("How the agent works")
    st.code(
        "User message\n"
        "    ↓\n"
        "create_agent / model node\n"
        "    ├── no tool needed ──→ final AIMessage\n"
        "    │\n"
        "    └── tool required\n"
        "           ↓\n"
        "       AIMessage(tool_calls=...)\n"
        "           ↓\n"
        "       Tool execution\n"
        "           ↓\n"
        "       ToolMessage(result)\n"
        "           ↓\n"
        "       model node sees tool result\n"
        "           ↓\n"
        "       final AIMessage\n"
        "\n"
        "InMemorySaver stores the thread state using thread_id.",
        language="text",
    )
    st.markdown(
        "**Streaming modes used here**\n"
        "- `messages`: streams model message chunks, including answer tokens.\n"
        "- `updates`: emits node-level state changes, so the UI can show tool requests and results.\n\n"
        "**Memory model**\n"
        "- Streamlit `session_state` stores what the UI displays.\n"
        "- LangGraph `InMemorySaver` stores the agent's actual conversation state.\n"
        "- Reusing the same `thread_id` continues the same conversation. A new thread ID starts a clean conversation."
    )
    st.info(
        "This project uses in-memory short-term memory for learning. It is not durable storage: "
        "the state disappears when the app process restarts."
    )
