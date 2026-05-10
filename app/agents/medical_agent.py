import json
import logging
from typing import AsyncGenerator

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from app.core.config import settings
from app.tools import calculate, search_knowledge_base

logger = logging.getLogger(__name__)


def create_llm():
    """Create LLM instance based on provider config."""
    temperature = settings.llm_temperature

    if settings.llm_provider == "deepseek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(
            model=settings.deepseek_model,
            temperature=temperature,
            api_key=settings.deepseek_api_key,
            api_base=settings.deepseek_api_base,
            streaming=True,
        )

    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=temperature,
        openai_api_key=settings.openai_api_key,
        streaming=True,
    )


SYSTEM_PROMPT = """You are a helpful, knowledgeable AI assistant specializing in medical and healthcare information.

You have access to these tools:
- calculate: for evaluating mathematical expressions
- get_current_time: for checking the current date and time
- search_knowledge_base: for searching the medical knowledge base (medical Q&A, hospital info, pricing)

When the user asks medical questions:
1. First use search_knowledge_base to find relevant information
2. Base your answers on the retrieved knowledge
3. Always clarify that you provide reference information, not a substitute for professional medical diagnosis

Use these tools when appropriate. Always respond in the same language the user uses."""


def create_agent():
    """Create the LangGraph ReAct agent."""
    llm = create_llm()
    tools = [calculate, search_knowledge_base]

    # Add get_current_time as a simple function tool
    from langchain_core.tools import tool

    @tool
    def get_current_time() -> str:
        """Get the current date and time."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    tools.append(get_current_time)

    return create_react_agent(llm, tools)


def convert_messages(messages: list[dict]) -> list:
    """Convert frontend message format to LangChain message list."""
    result = [SystemMessage(content=SYSTEM_PROMPT)]
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            result.append(HumanMessage(content=content))
        elif role == "assistant":
            result.append(AIMessage(content=content))
    return result


def _sse(event_type: str, content: str, **extra) -> str:
    data = {"type": event_type, "content": content, **extra}
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_agent_response(agent, messages: list[dict]) -> AsyncGenerator[str, None]:
    """Run the agent and yield SSE-formatted events."""
    lc_messages = convert_messages(messages)

    try:
        async for event in agent.astream_events(
            {"messages": lc_messages},
            version="v2",
        ):
            kind = event["event"]

            if kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if hasattr(chunk, "content") and chunk.content:
                    yield _sse("token", chunk.content)

            elif kind == "on_tool_start":
                name = event.get("name", "tool")
                tool_input = str(event["data"].get("input", ""))
                yield _sse("tool_start", f"Using tool: {name}", tool=name, input=tool_input[:200])

            elif kind == "on_tool_end":
                output = str(event["data"].get("output", ""))
                yield _sse("tool_end", output[:300])

    except Exception as e:
        logger.exception("Agent streaming error")
        yield _sse("error", f"An error occurred: {str(e)}")

    yield _sse("done", "")
