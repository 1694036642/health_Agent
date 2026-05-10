"""
Planner Agent: Decomposes complex tasks into sub-tasks.

Uses a "plan-then-execute" strategy:
1. Analyze user request and break into steps
2. Execute each step (possibly delegating to sub-agents)
3. Synthesize results into final answer
"""

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

logger = logging.getLogger(__name__)


class PlannerAgent:
    """Agent that decomposes complex tasks into executable steps."""

    PLANNER_PROMPT = """You are a task planner. Given a complex user request, break it down into
a sequence of concrete, executable steps.

For each step, specify:
1. What to do
2. Which tool to use (if any)
3. Expected output

Output format (JSON):
```json
{
  "plan": [
    {"step": 1, "action": "description", "tool": "tool_name or null", "depends_on": []},
    {"step": 2, "action": "description", "tool": "tool_name or null", "depends_on": [1]}
  ],
  "final_answer_format": "description of how to combine results"
}
```"""

    def __init__(self, llm):
        self.llm = llm

    def plan(self, request: str) -> list[dict]:
        """Generate a step-by-step plan for a request."""
        messages = [
            SystemMessage(content=self.PLANNER_PROMPT),
            HumanMessage(content=f"Request: {request}\n\nOutput the plan in JSON format."),
        ]

        try:
            result = self.llm.invoke(messages)
            text = result.content if hasattr(result, "content") else str(result)

            # Extract JSON from markdown code block
            json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            if json_match:
                text = json_match.group(1)

            plan_data = json.loads(text.strip())
            steps = plan_data.get("plan", [])
            logger.info(f"Planning: {request} → {len(steps)} steps")
            return steps
        except Exception as e:
            logger.warning(f"Planning failed: {e}, falling back to single step")
            return [{"step": 1, "action": request, "tool": None, "depends_on": []}]

    @staticmethod
    def format_plan(steps: list[dict]) -> str:
        """Format plan as readable text."""
        lines = ["## Execution Plan\n"]
        for step in steps:
            deps = step.get("depends_on", [])
            dep_str = f" (after step {deps})" if deps else ""
            tool_str = f" [{step.get('tool', 'none')}]" if step.get("tool") else ""
            lines.append(f"**Step {step['step']}**{tool_str}{dep_str}: {step['action']}")
        return "\n".join(lines)


class ExecutorAgent:
    """Execute planned steps using tools and LLM."""

    def __init__(self, llm):
        self.llm = llm
        self.tools = self._default_tools()
        self.agent = create_react_agent(self.llm, self.tools)

    def _default_tools(self):
        from app.tools import calculate, search_knowledge_base

        @tool
        def get_current_time() -> str:
            """Get the current date and time."""
            from datetime import datetime
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        return [calculate, search_knowledge_base, get_current_time]

    async def execute_step(self, step: dict, context: str = "") -> str:
        """Execute a single step, returning results."""
        action = step["action"]
        prompt = f"Execute this task:\n{action}\n\nContext from previous steps:\n{context}"

        try:
            messages = [HumanMessage(content=prompt)]
            result = ""
            async for event in self.agent.astream_events(
                {"messages": messages}, version="v2"
            ):
                if event["event"] == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if hasattr(chunk, "content") and chunk.content:
                        result += chunk.content
            return result or "[No output generated]"
        except Exception as e:
            logger.error(f"Step {step['step']} execution failed: {e}")
            return f"[Step failed: {e}]"


async def plan_and_execute(llm, request: str) -> str:
    """High-level function: plan then execute step by step."""
    planner = PlannerAgent(llm)
    executor = ExecutorAgent(llm)

    steps = planner.plan(request)
    results = []
    context = ""

    for step in steps:
        logger.info(f"Executing step {step['step']}/{len(steps)}: {step['action'][:60]}")
        result = await executor.execute_step(step, context)
        results.append({"step": step["step"], "action": step["action"], "result": result})
        context += f"\nStep {step['step']}: {result[:500]}\n"

    # Synthesize final answer
    synthesis_prompt = f"""Based on the following step-by-step results, provide a comprehensive final answer to the original request.

Original request: {request}

Execution results:
{json.dumps(results, ensure_ascii=False, indent=2)[:2000]}

Synthesize a clear, well-structured final answer:"""

    try:
        final = llm.invoke([HumanMessage(content=synthesis_prompt)])
        return final.content if hasattr(final, "content") else str(final)
    except Exception as e:
        logger.error(f"Synthesis failed: {e}")
        return "\n\n".join(f"**Step {r['step']}**: {r['result'][:300]}" for r in results)
