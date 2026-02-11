import openai.types.beta.chatkit.chat_session_workflow_param
import os
from typing import Literal, Union
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from graph.graph_data_models import GraphState,ConversationState
from graph.nodes import Nodes
from graph.router import Router
from utils.logger import OrchestratorLogger

async def create_graph(logger: OrchestratorLogger = None):
    # Initialize components
    node_handler = Nodes()
    router_handler = Router(logger=logger)

    # Define the graph
    workflow = StateGraph(ConversationState)

    # Add nodes
    workflow.add_node("decompose_query", node_handler.decompose_query)
    workflow.add_node("generation", node_handler.generation)
    workflow.add_node("more_info", node_handler.ask_more_info)
    workflow.add_node("human_approval", node_handler.human_approval)
    workflow.add_node("dynamic_agent", node_handler.dynamic_agent)

    # Add edges
    # Standard edges
    workflow.add_edge("decompose_query", "human_approval")
    
    # Conditional edge for human approval
    def route_human_approval(state: ConversationState) -> Literal["generation", "decompose_query"]:
        if state["status"] == "plan_ready":
            return "generation"
        return "decompose_query"

    # route after select_objective: if no current_objective -> END; else -> executor
    def route_after_select(state: ConversationState) -> Literal["dynamic_agent", "__end__"]:
        if state.get("current_objective") is None:
            return "__end__"
        return "dynamic_agent"


    # Conditional edges from START using the router
    workflow.add_conditional_edges(
        START,
        router_handler.router,
        {
            "decompose": "decompose_query",
            "more_info": "more_info"
        }
    )


    
    workflow.add_edge("generation", "dynamic_agent")
    workflow.add_edge("more_info", END)

    workflow.add_conditional_edges(
        "human_approval",
        route_human_approval,
        {
            "generation": "generation",
            "decompose_query": "decompose_query"
        }
    )

    workflow.add_conditional_edges(
        "dynamic_agent",
        lambda state: "agent" if len(state["completed_objectives"]) < len(state["objectives"]) else 'over',
        {
            "agent": "dynamic_agent",
            'over': END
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
