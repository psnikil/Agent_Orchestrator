"""Tools for executing shell commands using LangChain Community's ShellTool."""
from typing import Union, List
from langchain_community.tools.shell import ShellTool
from langchain.tools import tool

# Instantiate the ShellTool
_shell_tool = ShellTool()

@tool(parse_docstring = True)
def execute_command(commands: Union[str, List[str]]) -> str:
    """Executes a shell command or a list of commands.

    Args:
        commands: The command(s) to execute.

    Returns: 
        Output of the command.
    """
    try:
        # ShellTool expects 'commands' in input dict
        return _shell_tool.run({"commands": commands})
    except Exception as e:
        return f"Error executing command: {str(e)}"

__all__ = ["execute_command"]
