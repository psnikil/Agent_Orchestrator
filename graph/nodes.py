import json
from typing import Dict, Any, Literal
from graph.graph_data_models import GraphState
from services.ollama_data_models import OrchDecompose
from services.ollama_client import OllamaClient
import logging

logger = logging.getLogger("graph.nodes")

class Nodes:
    def __init__(self, state: GraphState):
        self.ollama_client = OllamaClient()
        self.state = state

    
    def decompose_query(self,state:GraphState)->GraphState:
        logger.info("--- ENTERING NODE: decompose_query ---")
        query = state["query"]
        
        decompose = self.ollama_client.orch_decompose_llm_f(query)
        
        state["generation"] = json.dumps(decompose.model_dump())
        state["status"] = None
        logger.info("--- EXITING NODE: decompose_query ---")
        return state


    def generation(self,state:GraphState)->GraphState:
        logger.info("--- ENTERING NODE: generation ---")
        tasks = state["generation"]

        answer = self.ollama_client.orch_generation_llm_f(tasks)

        state["generation"] = answer
        state["status"] = None
        logger.info("--- EXITING NODE: generation ---")
        return state

    def ask_more_info(self, state: GraphState) -> GraphState:
        logger.info("--- ENTERING NODE: ask_more_info ---")
        print("\n[Assistant]: I need more information to process your request.")
        logger.info("--- EXITING NODE: ask_more_info ---")
        return state