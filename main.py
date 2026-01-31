import os
import uuid
import json
from datetime import datetime
from typing import Dict, Any

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from graph.graph_data_models import GraphState
from graph.nodes import Nodes
from graph.router import Router

# Load environment variables
load_dotenv()

import logging

def create_graph():
    # Initialize components
    # We don't need to instantiate GraphState here; nodes receive it from LangGraph
    node_handler = Nodes(state=None)
    router_handler = Router(state=None)

    # Define the graph
    workflow = StateGraph(GraphState)


    # Add nodes
    workflow.add_node("decompose_query", node_handler.decompose_query)
    workflow.add_node("generation", node_handler.generation)
    workflow.add_node("more_info", node_handler.ask_more_info)

    # Add edges
    # Standard edges
    workflow.add_edge("decompose_query", "generation")
    workflow.add_edge("generation", END)
    workflow.add_edge("more_info", END)

    # Conditional edges from START using the router
    workflow.add_conditional_edges(
        START,
        router_handler.router,
        {
            "decompose": "decompose_query",
            "more_info": "more_info"
        }
    )

    # Initialize memory saver
    memory = MemorySaver()

    # Compile the graph with memory
    app = workflow.compile(checkpointer=memory)
    
    # Print the graph
    print("\n--- Compiled Graph ---")
    try:
        app.get_graph().print_ascii()
    except Exception as e:
        print(f"Could not print ASCII graph: {e}")
    print("----------------------\n")
    
    return app

def setup_logger(session_id: str):
    log_dir = "log_data"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"session_{session_id}.log")
    
    # Session logger
    logger = logging.getLogger(f"session_{session_id}")
    logger.setLevel(logging.INFO)
    
    # Graph logger (shared by nodes/router)
    graph_logger = logging.getLogger("graph")
    graph_logger.setLevel(logging.INFO)
    
    # Clear existing handlers if any
    if logger.hasHandlers():
        logger.handlers.clear()
    if graph_logger.hasHandlers():
        graph_logger.handlers.clear()
        
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    
    logger.addHandler(fh)
    graph_logger.addHandler(fh)
    
    return logger

def log_state(logger, node_name: str, state: Dict[str, Any]):
    logger.info(f"\n{'='*50}\nNODE: {node_name}\nSTATE:\n{json.dumps(state, default=str, indent=4)}\n{'='*50}\n")

def save_plan(content: str):
    artifact_dir = ".artifacts"
    os.makedirs(artifact_dir, exist_ok=True)
    plan_file = os.path.join(artifact_dir, "plan.md")
    
    with open(plan_file, "w") as f:
        f.write(content)
    print(f"\nSaved resulting markdown to {plan_file}")

def main():
    print("--- Welcome to the Agent Orchestrator CLI ---")
    print("Type your request or '/exit' to quit.")
    
    app = create_graph()
    
    # Generate a unique thread ID for the persistent session
    thread_id = str(uuid.uuid4())
    session_id = thread_id[:8] # Shorter ID for log filenames
    config = {"configurable": {"thread_id": thread_id}}
    
    # Setup logger for this session
    logger = setup_logger(session_id)

    last_generation = ""

    while True:
        try:
            user_input = input("\n[User]: ").strip()
            
            if user_input.lower() == '/exit':
                if last_generation:
                    save_plan(last_generation)
                print("Exiting...")
                break
            
            if not user_input:
                continue

            # Initial state for this interaction
            # Note: LangGraph will merge this with existing state in the thread
            initial_state = {"query": user_input}

            # Run the graph and stream outputs for intermediate state logging
            final_state = {}
            for update in app.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_update in update.items():
                    # Merge updates into local final_state view for logging
                    final_state.update(node_update)
                    log_state(logger, node_name, final_state)

            # Display the generation if available
            if "generation" in final_state and final_state["generation"]:
                # If generation is a JSON (from decompose), we might want to show it nicely
                # or just print it if it's the final answer.
                # In nodes.py, decompose sets generation to JSON, generation node sets it to the answer.
                last_generation = final_state["generation"]
                print(f"\n[Assistant]: {last_generation}")
            
        except KeyboardInterrupt:
            if last_generation:
                save_plan(last_generation)
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")

if __name__ == "__main__":
    main()
