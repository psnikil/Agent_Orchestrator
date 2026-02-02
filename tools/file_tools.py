import os
import shutil
from typing import Optional, Literal
from langchain.tools import tool

@tool
def create_file(file_path: str, content: str) -> str:
    """
    Creates a new file with the specified content. If no directory is specified in the file_path, it defaults to './data'.

    Args:
        file_path (str): The path or filename where the file should be created.
        content (str): The initial content to write to the file.

    Returns:
        str: A message indicating success or the error encountered.
    """
    try:
        # If no directory is specified, default to './data'
        if not os.path.dirname(file_path):
            file_path = os.path.join("./data", file_path)
            
        # Create directories if they don't exist
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content if content is not None else "")
        return f"Successfully created file at {file_path}"
    except Exception as e:
        return f"Error creating file: {str(e)}"

@tool
def delete_file(file_path: str) -> str:
    """
    Deletes the file at the specified path.

    Args:
        file_path (str): The path to the file to be deleted.

    Returns:
        str: A message indicating success or the error encountered.
    """
    try:
        if os.path.isfile(file_path):
            os.remove(file_path)
            return f"Successfully deleted file {file_path}"
        elif os.path.isdir(file_path):
            return f"Error: {file_path} is a directory. Use a directory deletion tool if available."
        else:
            return f"Error: File {file_path} not found."
    except Exception as e:
        return f"Error deleting file: {str(e)}"

@tool
def modify_file(file_path: str, content: str, mode: Literal["write", "append"] = "write") -> str:
    """
    Modifies an existing file by either overwriting it or appending content.

    Args:
        file_path (str): The path to the file to be modified.
        content (str): The content to write or append to the file.
        mode (Literal["write", "append"]): 'write' to overwrite the file, 'append' to add to the end. Defaults to 'write'.

    Returns:
        str: A message indicating success or the error encountered.
    """
    try:
        if not os.path.exists(file_path):
            return f"Error: File {file_path} does not exist."
        
        write_mode = "w" if mode == "write" else "a"
        with open(file_path, write_mode, encoding="utf-8") as f:
            f.write(content)
        return f"Successfully modified file {file_path} in {mode} mode."
    except Exception as e:
        return f"Error modifying file: {str(e)}"

@tool
def rename_file(old_path: str, new_path: str) -> str:
    """
    Renames a file or directory from old_path to new_path.

    Args:
        old_path (str): The current path of the file or directory.
        new_path (str): The new path or name for the file or directory.

    Returns:
        str: A message indicating success or the error encountered.
    """
    try:
        if not os.path.exists(old_path):
            return f"Error: {old_path} does not exist."
        os.rename(old_path, new_path)
        return f"Successfully renamed {old_path} to {new_path}"
    except Exception as e:
        return f"Error renaming: {str(e)}"

@tool
def move_file(source_path: str, destination_path: str) -> str:
    """
    Moves a file or directory from source_path to destination_path.

    Args:
        source_path (str): The current path of the file or directory.
        destination_path (str): The destination path where the file or directory should be moved.

    Returns:
        str: A message indicating success or the error encountered.
    """
    try:
        if not os.path.exists(source_path):
            return f"Error: {source_path} does not exist."
        
        # Ensure destination directory exists
        dest_dir = os.path.dirname(destination_path)
        if dest_dir:
            os.makedirs(dest_dir, exist_ok=True)
            
        shutil.move(source_path, destination_path)
        return f"Successfully moved {source_path} to {destination_path}"
    except Exception as e:
        return f"Error moving: {str(e)}"

@tool
def list_files(directory_path: str = ".") -> str:
    """
    Lists all files and directories in the specified path.The default path is './data for data files and ./ for all files in workspace'.

    Args:
        directory_path (str): The path to list contents of. Defaults to the current directory ('.').

    Returns:
        str: A formatted list of files and directories or an error message.
    """
    try:
        if not os.path.exists(directory_path):
            return f"Error: Directory {directory_path} does not exist."
        
        items = os.listdir(directory_path)
        if not items:
            return f"The directory {directory_path} is empty."
        
        formatted_list = [f"- {item} {'(dir)' if os.path.isdir(os.path.join(directory_path, item)) else '(file)'}" for item in sorted(items)]
        return f"Contents of {directory_path}:\n" + "\n".join(formatted_list)
    except Exception as e:
        return f"Error listing files: {str(e)}"
