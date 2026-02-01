import json
from typing import Dict, Any, Literal
from graph.graph_data_models import GraphState
from services.ollama_data_models import OrchDecompose
from services.ollama_client import OllamaClient
import logging

logger = logging.getLogger("graph.nodes")

class Nodes:
    def __init__(self, state: GraphState | None = None):
        self.ollama_client = OllamaClient()
        self.state = state

    
    def decompose_query(self, state: GraphState) -> GraphState:
        logger.info("--- ENTERING NODE: decompose_query ---")
        query = state["query"]
        human_edit = state["human_edits"][-1] if state["human_edits"] else None
        previous_gen = state["generation"] if state["generation"] else None
        
        decompose = self.ollama_client.orch_decompose_llm_f(
            query=query, 
            human_edit=human_edit, 
            previous_generation=previous_gen
        )

        state["tasks"] = decompose.subtasks
        
        state["generation"] = json.dumps(decompose.model_dump())
        state["status"] = None
        logger.info("--- EXITING NODE: decompose_query ---")
        return state


    def generation(self,state:GraphState)->GraphState:
        logger.info("--- ENTERING NODE: generation ---")
        tasks = state["generation"]

        answer = self.ollama_client.orch_generation_llm_f(tasks)

        state["generation"] = answer
        state["context"] += "\n [AI MESSAGE]: " + answer
        state["status"] = None
        logger.info("--- EXITING NODE: generation ---")
        return state

    def ask_more_info(self, state: GraphState) -> GraphState:
        logger.info("--- ENTERING NODE: ask_more_info ---")
        print("\n[Assistant]: I need more information to process your request.")
        if state["context"] == "":
            state["context"] = "\n [User Query]: " + state["query"]
        else:
            state["context"] += "\n [User Edit]: " + state["query"]
        logger.info("--- EXITING NODE: ask_more_info ---")
        return state

    def human_approval(self, state: GraphState) -> GraphState:
        from langgraph.types import interrupt
        logger.info("--- ENTERING NODE: human_approval ---")
        
        # Display the current decomposition
        try:
            plan_data = json.loads(state["generation"])
            print("\n--- Proposed Plan ---")
            print(f"Objective: {plan_data.get('objective')}")
            print("Subtasks:")
            for task in plan_data.get("subtasks", []):
                print(f" - {task}")
            print(f"Context: {plan_data.get('context')}")
            print("----------------------")
        except Exception as e:
            print(f"\nError parsing plan for display: {e}")
            print(f"Raw Plan: {state['generation']}")

        # Interrupt for human input
        # The value passed to resume() in the CLI will be returned here
        human_input = interrupt("Is this plan okay? (Type 'yes' to proceed, or provide edits)")
        
        if human_input.lower() == 'yes':
            state["status"] = "plan_ready"
        else:
            state["status"] = "human-edit_no"
            state["human_edits"].append(human_input)
            
        logger.info(f"--- HUMAN APPROVAL STATUS: {state['status']} ---")
        logger.info("--- EXITING NODE: human_approval ---")
        return state