from typing import List, Optional
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType, Tool
from langchain.tools.retriever import create_retriever_tool
from langchain.memory import ConversationSummaryBufferMemory

from langchain_community.tools.tavily_search import TavilySearchResults


def build_tools(retriever, have_tavily: bool) -> List[Tool]:
    tools: List[Tool] = []

    # Retriever
    retriever_tool = create_retriever_tool(
        retriever,
        name="vector_retriever",
        description="Use this to search the knowledge base for relevant context to answer questions.",
    )
    tools.append(retriever_tool)

    # Web Search (Tavily)
    if have_tavily:
        tools.append(
            TavilySearchResults(max_results=5, name="web_search", description="Search the web for up-to-date information.")
        )

    # Calculator (safe eval via python)
    def safe_calculate(expression: str) -> str:
        import math
        import re

        allowed = "0123456789+-*/().% eE"
        if any(ch not in allowed for ch in expression.replace(" ", "")):
            raise ValueError("Unsupported characters in expression.")
        try:
            # Limit builtins
            result = eval(expression, {"__builtins__": {"abs": abs, "round": round}}, {"math": math})
            return str(result)
        except Exception as e:
            return f"Calculation error: {e}"

    tools.append(
        Tool(
            name="calculator",
            description="Evaluate basic math expressions, e.g., (2 + 3) * 4.",
            func=safe_calculate,
        )
    )
    return tools


def build_agent(retriever, openai_model: str, have_tavily: bool, memory: Optional[ConversationSummaryBufferMemory] = None):
    llm = ChatOpenAI(model=openai_model, temperature=0.2)
    tools = build_tools(retriever, have_tavily)
    if memory is None:
        memory = ConversationSummaryBufferMemory(
            llm=llm,
            max_token_limit=1500,
            memory_key="chat_history",
            return_messages=True,
        )

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        memory=memory,
        handle_parsing_errors=True,
    )
    return agent, memory