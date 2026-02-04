"""Tools for executing Python code using LangChain Experimental's PythonREPLTool."""
from langchain_experimental.tools import PythonREPLTool
from langchain.tools import tool

# Instantiate the PythonREPLTool
_python_tool = PythonREPLTool()

@tool
def run_python_code(query: str) -> str:
    """
    Executes Python code in a REPL environment.
    
    Args:
        query (str): The Python code to execute.
        
    Returns:
        str: Output of the code execution.
    """
    try:
        # PythonREPLTool usually takes 'query' (the code) as valid input
        return _python_tool.run(query)
    except Exception as e:
        return f"Error executing Python code: {str(e)}"

__all__ = ["run_python_code"]
