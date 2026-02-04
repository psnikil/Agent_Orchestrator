"""Tools for operating system-level interactions such as launching applications, opening web browsers, searching files, and capturing screenshots."""
import os
import subprocess
import shutil
from typing import Optional, List
from langchain.tools import tool

class UbuntuOSTools:
    """
    Tools for interacting with a Ubuntu/Linux operating system.
    """

    @staticmethod
    @tool
    def open_browser(url: str) -> str:
        """
        Opens a URL in the default web browser on a Ubuntu system.

        Args:
            url (str): The URL to open (e.g., 'https://www.google.com').

        Returns:
            str: A message indicating if the browser was successfully opened or an error occurred.
        
        Usage:
            Use this tool when the user wants to view a specific website or when research requires 
            opening a page in the browser for visual inspection.
        """
        try:
            subprocess.Popen(['xdg-open', url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Successfully opened {url} in the default browser."
        except Exception as e:
            return f"Error opening browser: {str(e)}"

    @staticmethod
    @tool
    def open_app(app_name: str) -> str:
        """
        Launches an application by name on a Ubuntu system.

        Args:
            app_name (str): The command or name of the application to launch (e.g., 'gedit', 'calc').

        Returns:
            str: A message indicating if the application was successfully launched or an error occurred.
        
        Usage:
            Use this tool when the user needs to open a specific desktop application.
        """
        try:
            subprocess.Popen([app_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Successfully launched {app_name}."
        except Exception as e:
            return f"Error launching app '{app_name}': {str(e)}"

    @staticmethod
    @tool
    def take_screenshot(filename: str = "screenshot.png") -> str:
        """
        Captures a screenshot of the entire screen on a Ubuntu system.

        Args:
            filename (str): The name of the file to save the screenshot as. Defaults to 'screenshot.png'.

        Returns:
            str: A message indicating the path where the screenshot was saved or an error message.
        
        Usage:
            Use this tool when the user wants to capture the current state of their desktop or 
            when an agent needs to "see" what's on the screen.
        """
        try:
            # Use 'import' from ImageMagick as fallback if gnome-screenshot/scrot are not found
            # 'import -window root' captures the whole screen
            subprocess.run(['import', '-window', 'root', filename], check=True)
            return f"Screenshot saved to {os.path.abspath(filename)}"
        except Exception as e:
            return f"Error taking screenshot: {str(e)}. Ensure 'imagemagick' is installed."

    @staticmethod
    @tool
    def search_files(pattern: str, search_path: str = ".") -> str:
        """
        Searches for files matching a pattern within a directory tree on Ubuntu.

        Args:
            pattern (str): The filename pattern to search for (e.g., '*.pdf', 'budget*').
            search_path (str): The directory to start the search from. Defaults to current directory.

        Returns:
            str: A list of matching files or an error message.
        
        Usage:
            Use this tool when you need to find the location of a specific file or 
            files of a certain type in the filesystem.
        """
        try:
            cmd = ['find', search_path, '-name', pattern]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            files = result.stdout.strip().split('\n')
            if not files or files == ['']:
                return f"No files matching '{pattern}' found in {search_path}."
            return f"Found {len(files)} files:\n" + "\n".join(files[:20]) + ("\n... (truncated)" if len(files) > 20 else "")
        except Exception as e:
            return f"Error searching files: {str(e)}"

    @staticmethod
    @tool
    def download_file(url: str, save_path: str) -> str:
        """
        Downloads a file from a URL to a specified path on Ubuntu.

        Args:
            url (str): The URL of the file to download.
            save_path (str): The local path where the file should be saved.

        Returns:
            str: A message indicating if the download was successful.
        
        Usage:
            Use this tool to fetch images, documents, or other resources from the web.
        """
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            subprocess.run(['curl', '-L', url, '-o', save_path], check=True)
            return f"Successfully downloaded file to {save_path}"
        except Exception as e:
            return f"Error downloading file: {str(e)}"


class WindowsOSTools:
    """
    Tools for interacting with a Windows operating system.
    """

    @staticmethod
    @tool
    def open_browser(url: str) -> str:
        """
        Opens a URL in the default web browser on a Windows system.

        Args:
            url (str): The URL to open.

        Returns:
            str: Success or error message.
        """
        try:
            os.startfile(url)
            return f"Successfully opened {url} in Windows browser."
        except Exception as e:
            return f"Error opening browser on Windows: {str(e)}"

    @staticmethod
    @tool
    def open_app(app_name: str) -> str:
        """
        Launches an application on Windows.

        Args:
            app_name (str): The name of the application or executable (e.g., 'notepad', 'calc').

        Returns:
            str: Success or error message.
        """
        try:
            subprocess.Popen(['start', app_name], shell=True)
            return f"Successfully launched {app_name} on Windows."
        except Exception as e:
            return f"Error launching app '{app_name}' on Windows: {str(e)}"

    @staticmethod
    @tool
    def take_screenshot(filename: str = "screenshot.png") -> str:
        """
        Captures a screenshot on Windows using PowerShell.

        Args:
            filename (str): The name of the file to save.

        Returns:
            str: Path to the saved screenshot or error message.
        """
        try:
            ps_script = f"""
            Add-Type -AssemblyName System.Windows.Forms
            Add-Type -AssemblyName System.Drawing
            $Screen = [System.Windows.Forms.Screen]::PrimaryScreen
            $Bitmap = New-Object System.Drawing.Bitmap($Screen.Bounds.Width, $Screen.Bounds.Height)
            $Graphics = [System.Drawing.Graphics]::FromImage($Bitmap)
            $Graphics.CopyFromScreen($Screen.Bounds.X, $Screen.Bounds.Y, 0, 0, $Screen.Bounds.Size)
            $Bitmap.Save('{os.path.abspath(filename)}')
            $Graphics.Dispose()
            $Bitmap.Dispose()
            """
            subprocess.run(["powershell", "-Command", ps_script], check=True)
            return f"Screenshot saved to {os.path.abspath(filename)}"
        except Exception as e:
            return f"Error taking screenshot on Windows: {str(e)}"

    @staticmethod
    @tool
    def search_files(pattern: str, search_path: str = ".") -> str:
        """
        Searches for files matching a pattern on Windows using PowerShell.

        Args:
            pattern (str): The filename pattern (e.g., '*.txt').
            search_path (str): The directory to search in.

        Returns:
            str: List of matching files.
        """
        try:
            ps_cmd = f"Get-ChildItem -Path '{search_path}' -Filter '{pattern}' -Recurse | Select-Object -ExpandProperty FullName"
            result = subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True, text=True, check=True)
            files = result.stdout.strip().split('\n')
            if not files or files == ['']:
                return f"No files matching '{pattern}' found on Windows."
            return f"Found {len(files)} files:\n" + "\n".join(files[:20])
        except Exception as e:
            return f"Error searching files on Windows: {str(e)}"

    @staticmethod
    @tool
    def download_file(url: str, save_path: str) -> str:
        """
        Downloads a file from a URL on Windows using PowerShell.

        Args:
            url (str): The URL to download from.
            save_path (str): The local path to save to.

        Returns:
            str: Success or error message.
        """
        try:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            ps_cmd = f"Invoke-WebRequest -Uri '{url}' -OutFile '{save_path}'"
            subprocess.run(["powershell", "-Command", ps_cmd], check=True)
            return f"Successfully downloaded file to {save_path}"
        except Exception as e:
            return f"Error downloading file on Windows: {str(e)}"
