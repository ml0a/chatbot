"""Helpers for consuming LangChain v2 agent stream events."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any


TraceCallback = Callable[[str], None]


def _text_from_content(content: Any) -> str:
    """Extract readable text from common LangChain message content formats."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        pieces: list[str] = []
        for block in content:
            if isinstance(block, str):
                pieces.append(block)
            elif isinstance(block, dict):
                if block.get("type") in {"text", "output_text"}:
                    text_value = block.get("text")
                    if isinstance(text_value, str):
                        pieces.append(text_value)
        return "".join(pieces)

    return ""


def stream_agent_response(
    agent: Any,
    user_text: str,
    thread_id: str,
    on_trace: TraceCallback | None = None,
) -> Iterator[str]:
    """Yield final-answer text chunks while reporting agent/tool lifecycle events.

    ``messages`` streams token/message chunks. ``updates`` exposes node-level state
    changes, which makes tool calls and tool results visible for learning.
    """
    config = {"configurable": {"thread_id": thread_id}}

    events = agent.stream(
        {"messages": [{"role": "user", "content": user_text}]},
        config=config,
        stream_mode=["messages", "updates"],
        version="v2",
    )

    for event in events:
        event_type = event.get("type")
        data = event.get("data", {})

        if event_type == "updates" and isinstance(data, dict):
            for node_name, node_update in data.items():
                if not isinstance(node_update, dict):
                    continue

                new_messages = node_update.get("messages", [])
                if not isinstance(new_messages, list):
                    new_messages = [new_messages]

                for message in new_messages:
                    tool_calls = getattr(message, "tool_calls", None) or []
                    if tool_calls:
                        for tool_call in tool_calls:
                            tool_name = tool_call.get("name", "unknown_tool")
                            arguments = tool_call.get("args", {})
                            if on_trace:
                                on_trace(
                                    f"Model requested tool `{tool_name}` with arguments: `{arguments}`"
                                )

                    message_type = getattr(message, "type", "")
                    if message_type == "tool":
                        tool_name = getattr(message, "name", None) or node_name
                        preview = _text_from_content(getattr(message, "content", ""))
                        if len(preview) > 420:
                            preview = preview[:420] + "…"
                        if on_trace:
                            on_trace(f"Tool `{tool_name}` returned: {preview or '[non-text result]'}")

        elif event_type == "messages":
            # LangChain v2 message events contain (message_chunk, metadata).
            if not isinstance(data, (tuple, list)) or len(data) != 2:
                continue

            message_chunk, metadata = data
            if not isinstance(metadata, dict):
                continue

            # The standard create_agent model node is named "model". Ignore tool
            # argument chunks and non-model nodes; only user-facing answer text is
            # forwarded to Streamlit's typewriter renderer.
            if metadata.get("langgraph_node") != "model":
                continue

            if getattr(message_chunk, "tool_call_chunks", None):
                # A model may stream partial JSON tool arguments here. Those are
                # execution details, not part of the assistant's visible answer.
                continue

            text = _text_from_content(getattr(message_chunk, "content", ""))
            if text:
                yield text
