from langchain_core.messages import AIMessage
import os
import uuid
import asyncio
import json
from datetime import datetime
from typing import Dict, Any, Optional

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from langchain_core.messages import HumanMessage

from graph.graph_data_models import GraphState
from workflows.task_decomposer import create_graph
from utils.logger import OrchestratorLogger

# load the langsmith the env variables



# Load environment variables
load_dotenv()


if not os.getenv("TAVILY_API_KEY"):
    print('no tavily api key')
else:
    os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

    

os.environ["LANGSMITH_TRACING_V2"] = os.getenv("LANGSMITH_TRACING_V2")
os.environ["LANGSMITH_API_KEY"] = os.environ.get("LANGSMITH_API_KEY") #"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"
os.environ["LANGSMITH_PROJECT"] = os.environ.get("LANGSMITH_PROJECT")
os.environ["LANGSMITH_ENDPOINT"] = os.environ.get("LANGSMITH_ENDPOINT")

def save_plan(content: str):
    artifact_dir = ".artifacts"
    os.makedirs(artifact_dir, exist_ok=True)
    plan_file = os.path.join(artifact_dir, "plan.md")
    
    with open(plan_file, "w") as f:
        f.write(content)
    print(f"\nSaved resulting markdown to {plan_file}")

async def run_interaction(app, initial_input: Any, config: Dict, logger: OrchestratorLogger) -> Dict:
    """Runs a single interaction through the graph, handling interrupts."""
    current_input = initial_input
    final_state = {}
    
    while True:
        interrupt_found = False
        # Stream the graph execution
        async for update in app.astream(current_input, config=config, stream_mode="updates"):
            if "__interrupt__" in update:
                interrupt_found = True
                interrupt_val = update["__interrupt__"][0]
                
                print(f"\n[Assistant]: {interrupt_val.value}")
                human_response = input("[User Edit]: ").strip()
                
                # Resume with the human response
                current_input = Command(resume=human_response)
                break
            
            for node_name, node_update in update.items():
                final_state.update(node_update)
                logger.log_state(node_name, final_state)

        if not interrupt_found:
            break
            
    return final_state

async def main():
    print("--- Welcome to the Agent Orchestrator CLI ---")
    print("Type your request or '/exit' to quit.")
    
    thread_id = str(uuid.uuid4())
    session_id = thread_id[:8]
    orchestrator_logger = OrchestratorLogger(session_id)
    app = await create_graph(logger=orchestrator_logger)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 500}
    
    context = ""
    last_generation = ""
    messages = []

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
            messages.append(HumanMessage(content=user_input))
            # Interact with the graph
            initial_state = {
                "messages": messages,
                "final_goal": "", 
                "agent_context": "", 
                "current_objective": "", 
                "objectives": [],
                "completed_objectives": [],
                "route_taken": [], 
                "human_edits": [], 
                "status": None,
                "answer": "",
                "context": context
            }
            
            final_state = await run_interaction(app, initial_state, config, orchestrator_logger)
            print(final_state)
            # Process final results
            if 'answer' in final_state and final_state["answer"]:
                last_generation = final_state["answer"]
                print(f"\n[Assistant]: {last_generation}")
                print(f"\n[Context] in state: {final_state['context']}")
                # final_state['context'] += "\n[AI MESSAGE]: " + last_generation
            context += final_state['context']
            messages.append(AIMessage(content=final_state['answer']))
            
        except KeyboardInterrupt:
            if last_generation:
                save_plan(last_generation)
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")

if __name__ == "__main__":
    asyncio.run(main())
