import os
import shutil
from typing import Optional, Literal
from langchain.tools import tool

from pydantic import BaseModel
from pydantic_settings import BaseSettings
from typing import Literal, List
from langchain_core.messages import SystemMessage, HumanMessage,AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent
from tools.file_tools import create_file, delete_file, modify_file, rename_file, move_file, list_files
from tools.web_tools import web_search_duckduckgo
import os


from dotenv import load_dotenv
load_dotenv()


@tool(parse_docstring = True)
def web_research_agent(query: str, context: Optional[str] = None):
    """
    Spawns a specialized web research agent to search the web, collect ideas in a scratchpad,
    and draft a comprehensive report or article based on the findings.
    
    Args:
        query (str): The research query or topic.
        context (Optional[str]): Background context or previous conversation history.
    """
    

    llm = ChatOllama(
        model=os.getenv("SUBAGENT_OLLAMA_MODEL", "llama3.1:8b"),
        temperature=0.3,
    )
    
    os.makedirs(".artifacts", exist_ok=True)
    
    system_prompt = f"""
    Background Information: {context}

    You are a specialized Web Research Agent. Your goal is to gather information and build a comprehensive research scratchpad at `.artifacts/scratchpad.md` before providing a final answer.

    ### MANDATORY WORKFLOW run for 3 iterations:
    1. **Search**: Call `web_search_duckduckgo(query=...)`.
    2. **Collect**: Review search results and call `create_file` or `modify_file` to save your findings.
       - **Tool Arguments**: Use `file_path=".artifacts/scratchpad.md"` and `content="..."`.
       - **NO EMPTY CONTENT**: You MUST have actual research findings to write.
    3. **Finalize**: Provide the final synthesis as a report.

    ### RULES:
    - NEVER call multiple tools in one turn.
    - NEVER use an empty string for content.
    ### DETAIL LEVELS (Default to 2):
    If the user specifies a detail level or if one is inferred, use the following scale:
    - **Level 1**: A concise summary of the key findings.
    - **Level 2 (Default)**: A well-structured report with short details for each key point.
    - **Level 3**: A comprehensive, one-page article discussing each key point thoroughly.

    """

    tools = [web_search_duckduckgo,create_file,modify_file]    
    
    web_researcher = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )
    
    print(f"Executing web research agent for: {query}")
    result = web_researcher.invoke({
        "messages": [("user", f"Research the following: {query}. \n\nIMPORTANT: Use the `create_file` tool to save findings to the scratchpad before answering.")]
    })

    return result