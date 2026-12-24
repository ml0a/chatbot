"""Agent construction: model + tools + prompt + short-term memory."""

from __future__ import annotations

import os
from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from agent.prompts import SYSTEM_PROMPT
from agent.tools import calculate_expression


def build_agent(model_name: str | None = None, enable_web_search: bool = True) -> Any:
    """Build and return the LangChain agent.

    InMemorySaver provides thread-scoped short-term memory. It is intentionally
    in-memory for this learning app: data is lost when the app process restarts.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")

    selected_model = model_name or os.getenv("OPENAI_MODEL", "gpt-6.1-sol")
    model = ChatOpenAI(model=selected_model)

    tools = [calculate_expression]

    if enable_web_search:
        if not os.getenv("TAVILY_API_KEY"):
            raise RuntimeError("TAVILY_API_KEY is missing, but web search was enabled.")
        from langchain_tavily import TavilySearch

        tavily_search = TavilySearch(
            max_results=5,
            topic="general",
            include_answer=False,
            include_raw_content=False,
        )
        tools.append(tavily_search)

    # One checkpointer instance is shared by all threads handled by this agent.
    checkpointer = InMemorySaver()

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
