import math

from langchain_core.tools import tool


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Use this for any calculations or math problems.
    Input should be a valid mathematical expression like '2 + 2', 'sqrt(16)**2', or 'sin(pi/4)'."""
    allowed = {
        k: getattr(math, k) for k in dir(math) if not k.startswith("_")
    }
    allowed.update({"abs": abs, "max": max, "min": min, "round": round, "sum": sum})
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"
