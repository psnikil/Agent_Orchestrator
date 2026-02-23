""" These are tools to steer the LLM eg: think_tool- this forces the LLM to reason about its response"""

from langchain.tools import tool
from tools.data_models import ThinkArgs

@tool(
    parse_docstring=True, 
    args_schema=ThinkArgs,
    description="""Tool for strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Don Nots
    1. Do not return the tool call in the reflection
    
    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    
)
def think_tool(reflection: str) -> str:
    reflection = str(reflection).strip()
    return f"Reflection recorded: {reflection}"