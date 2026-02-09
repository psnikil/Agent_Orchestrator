import json
from typing import Dict, Any, Literal
from graph.graph_data_models import GraphState, ReActState
from services.ollama_data_models import OrchDecompose
from services.ollama_client import OllamaClient
from langchain_core.messages import SystemMessage, BaseMessage
import logging
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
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

        state["agent_data"] = decompose
        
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
        
        logger.info("--- ENTERING NODE: human_approval ---")
        
        # Display the current decomposition
        try:
            plan_data = state['agent_data'].model_dump()
            print("\n--- Proposed Plan ---")
            print("the keys are ", plan_data.keys())
            print(f"Objective: {plan_data.get('final_goal')}")
            print("Objectives:")
            for task in plan_data.get("objectives", []):
                print(f" - {task}")
            print(f"Context: {plan_data.get('context')}")
            print("----------------------")
        except Exception as e:
            print(f"\nError parsing plan for display: {e}")
            print(f"Raw Plan: {state['agent_data']}")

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


    def react_agent_node(self, state: ReActState, config: RunnableConfig) -> Dict[str, Any]:

        """
        Node for the ReAct agent to call the model.
        """
        logger.info("--- ENTERING NODE: react_agent_node ---")
        llm = config.get("configurable", {}).get("llm")
        system_prompt = config.get("configurable", {}).get("system_prompt")
        
        if not llm:
            raise ValueError("LLM not found in config. Ensure it's passed via configurable.")

        messages = state["messages"]
        if system_prompt:
            # Prepend custom system prompt if provided
            messages = [SystemMessage(content=system_prompt)] + messages
        
        response = llm.invoke(messages)
        
        logger.info("--- EXITING NODE: react_agent_node ---")
        return {
            "messages": [response],
            "iterations": state.get("iterations", 0) + 1
        }

    def dynamic_agent(self, state: GraphState, config: RunnableConfig) -> GraphState:
        """
        Node for the dynamic agent to call the model.
        """
        logger.info("--- ENTERING NODE: dynamic_agent_node ---")

        agent_data = state["agent_data"].model_dump()
        final_goal = agent_data["final_goal"]
        agent_context = agent_data["context"]
        completed_objectives = state["completed_objectives"]
        objective = agent_data["objectives"][len(completed_objectives)]
        state['agent_loops'] += 1

        logger.info(f"--- Agent Loop: {state['agent_loops']} ---")
        logger.info(f"--- Objective: {objective} ---")
        
        print("\n Objective: ", objective)
        state['agent_objective'] = objective
        # brute forcing the context
        state["context"] += "\n [AI AGENT MESSAGE]: " + agent_context

        response = self.ollama_client.dynamic_deep_agent_llm_f(
            context = agent_context,
            objective=objective, 
            achieved_objectives=completed_objectives, 
            final_goal=final_goal
        )

        state["generation"] = response
        state["context"] += "\n [AI AGENT MESSAGE]: " + response
        state["status"] = None
        state['completed_objectives'].append(objective)

        
        logger.info(f"--- Agent Response: {response} ---")
        logger.info("--- EXITING NODE: dynamic_agent_node ---")

        
        return state