"""Tools for comprehensive file system operations using LangChain Community's FileManagementToolkit."""
from typing import Optional, Literal
from langchain_community.agent_toolkits import FileManagementToolkit
from langchain_community.tools.file_management.copy import CopyFileTool
from langchain_community.tools.file_management.delete import DeleteFileTool
from langchain_community.tools.file_management.file_search import FileSearchTool
from langchain_community.tools.file_management.list_dir import ListDirectoryTool
from langchain_community.tools.file_management.move import MoveFileTool
from langchain_community.tools.file_management.read import ReadFileTool
from langchain_community.tools.file_management.write import WriteFileTool
from langchain.tools import tool

# Initialize tools
# We use root_dir=None to allow absolute paths and CWD-relative paths.
_copy_tool = CopyFileTool()
_delete_tool = DeleteFileTool()
_search_tool = FileSearchTool()
_list_tool = ListDirectoryTool()
_move_tool = MoveFileTool()
_read_tool = ReadFileTool()
_write_tool = WriteFileTool() # Handles both create and modify (overwrite/append)

@tool
def create_file(file_path: str, content: str) -> str:
    """
    Creates a new file with the specified content.
    
    Args:
        file_path (str): The path where the file should be created.
        content (str): The content to write to the file.
        
    Returns:
        str: Success or error message.
    """
    try:
        # WriteFileTool takes 'text' instead of 'content'
        return _write_tool.run({"file_path": file_path, "text": content})
    except Exception as e:
        return f"Error creating file: {str(e)}"

@tool
def delete_file(file_path: str) -> str:
    """
    Deletes the file at the specified path.
    
    Args:
        file_path (str): The path of the file to delete.
        
    Returns:
        str: Success or error message.
    """
    try:
        return _delete_tool.run({"file_path": file_path})
    except Exception as e:
        return f"Error deleting file: {str(e)}"

@tool
def modify_file(file_path: str, content: str, mode: Literal["write", "append"] = "write") -> str:
    """
    Modifies an existing file by either overwriting it or appending content.
    
    Args:
        file_path (str): The path to the file to be modified.
        content (str): The content to write or append.
        mode (str): 'write' to overwrite, 'append' to add to the end. Defaults to 'write'.
        
    Returns:
        str: Success or error message.
    """
    try:
        append_flag = (mode == "append")
        return _write_tool.run({"file_path": file_path, "text": content, "append": append_flag})
    except Exception as e:
        return f"Error modifying file: {str(e)}"

@tool
def rename_file(old_path: str, new_path: str) -> str:
    """
    Renames (moves) a file or directory from old_path to new_path.
    
    Args:
        old_path (str): The current path.
        new_path (str): The new path or name.
        
    Returns:
        str: Success or error message.
    """
    try:
        return _move_tool.run({"source_path": old_path, "destination_path": new_path})
    except Exception as e:
        return f"Error renaming file: {str(e)}"

@tool
def move_file(source_path: str, destination_path: str) -> str:
    """
    Moves a file or directory from source_path to destination_path.
    
    Args:
        source_path (str): The current path.
        destination_path (str): The destination path.
        
    Returns:
        str: Success or error message.
    """
    try:
        return _move_tool.run({"source_path": source_path, "destination_path": destination_path})
    except Exception as e:
        return f"Error moving file: {str(e)}"

@tool
def list_files(directory_path: str = ".") -> str:
    """
    Lists all files and directories in the specified path. Defaults to current directory (workspace root).
    
    Args:
        directory_path (str): The path to list contents of. Defaults to '.'.
        
    Returns:
        str: List of files and directories.
    """
    try:
        if not directory_path:
             directory_path = "."
        return _list_tool.run({"dir_path": directory_path})
    except Exception as e:
        return f"Error listing files: {str(e)}"

@tool
def read_file(file_path: str) -> str:
    """
    Reads the contents of a file.
    
    Args:
        file_path (str): The path of the file to read.
        
    Returns:
        str: The file contents.
    """
    try:
        return _read_tool.run({"file_path": file_path})
    except Exception as e:
        return f"Error reading file: {str(e)}"

@tool
def copy_file(source_path: str, destination_path: str) -> str:
    """
    Copies a file from source_path to destination_path.
    
    Args:
        source_path (str): The path of the file to copy.
        destination_path (str): The path where the copy should be created.
        
    Returns:
        str: Success or error message.
    """
    try:
        return _copy_tool.run({"source_path": source_path, "destination_path": destination_path})
    except Exception as e:
        return f"Error copying file: {str(e)}"

@tool
def file_search(query: str, directory_path: str = ".") -> str:
    """
    Searches for files matching a query.
    
    Args:
        query (str): The search query (regex or glob depending on backend, typically regex name search).
        directory_path (str): Directory to search in. Defaults to '.'.
        
    Returns:
        str: Search results.
    """
    try:
        # FileSearchTool typically takes 'query' (term) and 'dir_path'
        # Let's double check schema if possible, but standard usage:
        return _search_tool.run({"pattern": query, "dir_path": directory_path})
    except Exception as e:
        # Fallback if arguments differ
        return f"Error searching files: {str(e)}"

__all__ = [
    "create_file",
    "delete_file",
    "modify_file",
    "rename_file",
    "move_file",
    "list_files",
    "read_file",
    "copy_file",
    "file_search",
]
