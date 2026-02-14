from typing import Dict, Any, Literal, Optional

from graph.graph_data_models import GraphState, ReActState, ConversationState
from services.ollama_data_models import OrchDecompose
from services.ollama_client import OllamaClient
import logging

from utils.logger import OrchestratorLogger

logger = logging.getLogger("graph.router")

# Routers should never modify the state
class Router:
    def __init__(self, logger: Optional[OrchestratorLogger] = None):

        self.ollama_client = OllamaClient()
        self.orchestrator_logger = logger

    def router(self, state: ConversationState) -> str:
        logger.info("--- ENTERING ROUTER ---")
        print("the state messages are ", state["messages"])
        query = state["messages"][-1].content

        print(f"The router input query: {query}")

        route = self.ollama_client.planner_router_llm_f(query)

        # if "route_taken" not in state or state["route_taken"] is None:
        #     state["route_taken"] = []
        
        # state["route_taken"].append(route.route)
        
        if self.orchestrator_logger:
            self.orchestrator_logger.log_state("ROUTER", state, is_router=True)
            
        logger.info(f"--- ROUTER DECISION: {route.route} ---")
        return route.route

    def react_agent_router(self, state: ReActState) -> Literal["tools", "__end__"]:
        """
        Conditional router for the ReAct agent.
        """
        logger.info("--- ENTERING ROUTER: react_agent_router ---")
        messages = state["messages"]
        last_message = messages[-1]
        
        if state.get("iterations", 0) >= state.get("max_iterations", 10):
            logger.info("--- ROUTER DECISION: max iterations reached ---")
            return "__end__"
            
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            logger.info("--- ROUTER DECISION: tools ---")
            return "tools"
            
        logger.info("--- ROUTER DECISION: end ---")
        return "__end__"

    def edit_files_router(self, state: ConversationState) -> str:
        logger.info("--- ENTERING EDIT FILES ROUTER ---")
        query = f"""
        User query: {state["messages"][0].content}
        Agent context: {state["agent_context"]}
        Agent final goal: {state["final_goal"]}
        Agent objectives: {state["objectives"]}
        """

        print(f"The edit files router input query: {query}")

        route = self.ollama_client.edit_files_router_llm_f(query)
        
        if self.orchestrator_logger:
            self.orchestrator_logger.log_state("EDIT FILES ROUTER", state, is_router=True)
            
        logger.info(f"--- EDIT FILES ROUTER DECISION: {route.route} ---")
        return route.route

    def chat_router(self, state: ConversationState) -> str:
        logger.info("--- ENTERING CHAT ROUTER ---")
        user_query = state["messages"][-1].content
        chat_history = state["context"]

        print(f"The chat router input query: {user_query}")
        print(f"The chat router input chat context: {chat_history}")

        route = self.ollama_client.chat_router_llm_f(user_query, chat_history)
        
        if self.orchestrator_logger:
            self.orchestrator_logger.log_state("CHAT ROUTER", state, is_router=True)
            
        logger.info(f"--- CHAT ROUTER DECISION: {route.route} ---")
        return route.route