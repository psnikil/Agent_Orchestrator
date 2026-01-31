from typing import Dict, Any, Literal
from graph.graph_data_models import GraphState
from services.ollama_data_models import OrchDecompose
from services.ollama_client import OllamaClient
import logging

logger = logging.getLogger("graph.router")

class Router:
    def __init__(self, state: GraphState):
        self.ollama_client = OllamaClient()
        self.state = state

    def router(self, state: GraphState) -> str:
        logger.info("--- ENTERING ROUTER ---")
        query = state["query"]

        route = self.ollama_client.orch_router_llm_f(query)

        if "route_taken" not in state or state["route_taken"] is None:
            state["route_taken"] = []
        
        state["route_taken"].append(route.route)
        
        logger.info(f"--- ROUTER DECISION: {route.route} ---")
        return route.route