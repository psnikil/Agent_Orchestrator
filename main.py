import os
import uuid
import json
from datetime import datetime
from typing import Dict, Any

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from graph.graph_data_models import GraphState
from workflows.task_decomposer import create_graph
from utils.logger import OrchestratorLogger

# Load environment variables
load_dotenv()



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
    
    # Generate a unique thread ID for the persistent session
    thread_id = str(uuid.uuid4())
    session_id = thread_id[:8] # Shorter ID for log filenames
    
    # Setup logger first so it can be passed to components
    orchestrator_logger = OrchestratorLogger(session_id)
    
    app = create_graph(logger=orchestrator_logger)
    
    config = {"configurable": {"thread_id": thread_id}}
    
    last_generation = ""
    context = ""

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
            initial_state = {"query": user_input, "context": context, "generation": "", "route_taken": [], "human_edits": [], "status": None}
            # context += "\n[USER MESSAGE]: " + user_input
            # Run the graph and stream outputs for intermediate state logging
            final_state = {}
            for update in app.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_update in update.items():
                    # Merge updates into local final_state view for logging
                    final_state.update(node_update)
                    orchestrator_logger.log_state(node_name, final_state)

            # Display the generation if available
            if "generation" in final_state and final_state["generation"]:
                # If generation is a JSON (from decompose), we might want to show it nicely
                # or just print it if it's the final answer.
                # In nodes.py, decompose sets generation to JSON, generation node sets it to the answer.
                last_generation = final_state["generation"]
                print(f"\n[Assistant]: {last_generation}")
                print(f"\n[Context] in state: {final_state['context']}")
                final_state['context'] += "\n[AI MESSAGE]: " + last_generation
            context = final_state['context']
            print(f"\nContexts: {context}")
            
        except KeyboardInterrupt:
            if last_generation:
                save_plan(last_generation)
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")

if __name__ == "__main__":
    main()
