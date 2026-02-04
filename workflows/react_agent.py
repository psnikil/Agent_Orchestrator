import os
from typing import List, Optional, Any, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from graph.graph_data_models import ReActState
from graph.nodes import Nodes
from graph.router import Router
from services.ollama_client import OllamaClient
from tools.file_tools import create_file, delete_file, modify_file, rename_file, move_file, list_files
from tools.cli_tools import execute_command
from tools.python_tools import run_python_code
from tools.skills_tools import list_skills, run_skill

def create_react_agent(
    context: str,
    objective: str,
    task: str,
    previous_tasks: Optional[List[str]] = None,
    tasks_completed: Optional[List[str]] = None,
    max_tools: Optional[List[str]] = None,
    max_iterations: int = 10,
    system_prompt: Optional[str] = None,
    **kwargs
):
    """
    Creates a LangGraph representation of a ReAct agent.
    """
    ollama = OllamaClient()
    llm = ollama.react_agent_llm_f(
        context=context,
        task=task,
        previous_tasks=previous_tasks,
        tasks_completed=tasks_completed,
        **kwargs
    )

    # Initialize handlers
    node_handler = Nodes()
    router_handler = Router()

    # Define all available tools
    all_tools = [
        create_file, delete_file, modify_file, rename_file, move_file, list_files,
        execute_command, run_python_code, list_skills, run_skill
    ]

    # Filter tools based on max_tools
    if max_tools is None:
        tools = all_tools
    elif max_tools == []:
        tools = []
    else:
        tools = [t for t in all_tools if t.name in max_tools]

    # Bind tools to LLM
    if tools:
        llm_with_tools = llm.bind_tools(tools)
    else:
        llm_with_tools = llm

    # Define the graph
    react_agent = StateGraph(ReActState)

    # Add nodes
    react_agent.add_node("agent", node_handler.react_agent_node)
    
    if tools:
        react_agent.add_node("tools", ToolNode(tools))

    react_agent.add_edge(START, "agent")
    
    if tools:
        react_agent.add_conditional_edges(
            "agent",
            router_handler.react_agent_router,
            {
                "tools": "tools",
                "__end__": END
            }
        )
        react_agent.add_edge("tools", "agent")
    else:
        react_agent.add_edge("agent", END)

    # Compile the graph
    # Pass the llm and system_prompt via config
    return react_agent.compile().with_config({
        "configurable": {
            "llm": llm_with_tools,
            "system_prompt": system_prompt
        }
    })

