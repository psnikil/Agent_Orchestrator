"""Tools for executing shell commands using LangChain Community's ShellTool."""
from typing import Union, List
from langchain_community.tools.shell import ShellTool
from langchain.tools import tool

# Instantiate the ShellTool
_shell_tool = ShellTool()

@tool
def execute_command(commands: Union[str, List[str]]) -> str:
    """
    Executes a shell command or a list of commands.
    
    Args:
        commands (Union[str, List[str]]): The command(s) to execute.
        
    Returns:
        str: Output of the command.
    """
    try:
        # ShellTool expects 'commands' in input dict
        return _shell_tool.run({"commands": commands})
    except Exception as e:
        return f"Error executing command: {str(e)}"

__all__ = ["execute_command"]
