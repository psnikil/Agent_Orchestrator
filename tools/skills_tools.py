"""Tools for discovering and executing modular skills located in the project's skills directory."""
import os
import subprocess
import sys
from typing import List, Optional
from langchain.tools import tool

SKILLS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "skills"))

@tool(parse_docstring = True)
def list_skills() -> str:
    """Lists all available skills in the skills directory.

    Returns:
        A formatted list of available skills or a message if none are found.
    """
    try:
        if not os.path.exists(SKILLS_DIR):
            return f"Skills directory not found at {SKILLS_DIR}"
            
        skills = [d for d in os.listdir(SKILLS_DIR) if os.path.isdir(os.path.join(SKILLS_DIR, d))]
        if not skills:
            return "No skills found in the skills directory."
            
        return "Available skills:\n- " + "\n- ".join(sorted(skills))
    except Exception as e:
        return f"Error listing skills: {str(e)}"

@tool(parse_docstring = True)
def run_skill(skill_name: str, args: Optional[List[str]] = None) -> str:
    """Executes a specific skill from the skills directory.
    Each skill should have a 'main.py' or 'run.py' entry point.

    Args:
        skill_name: The name of the skill to run (the folder name).
        args: Optional list of arguments to pass to the skill.

    Returns:
        The output of the skill execution or an error message.
    """
    try:
        skill_path = os.path.join(SKILLS_DIR, skill_name)
        if not os.path.exists(skill_path):
            return f"Skill '{skill_name}' not found."
            
        # Look for entry point
        entry_point = None
        for file in ["main.py", "run.py"]:
            if os.path.exists(os.path.join(skill_path, file)):
                entry_point = os.path.join(skill_path, file)
                break
                
        if not entry_point:
            return f"No entry point (main.py or run.py) found for skill '{skill_name}'."
            
        # Execute the skill
        skill_args = args if args is not None else []
        cmd = [sys.executable, entry_point] + skill_args
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False
        )
        
        output = result.stdout.strip()
        error = result.stderr.strip()
        
        if result.returncode == 0:
            return f"Skill '{skill_name}' executed successfully:\n{output}"
        else:
            return f"Skill '{skill_name}' failed with return code {result.returncode}.\nError: {error}"
            
    except Exception as e:
        return f"Error running skill: {str(e)}"