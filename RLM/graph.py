

from typing import Literal
from RLM.nodes import repl_executor_node
from RLM.nodes import root_lm_node, check_termination_node
from RLM.data_models import RLMState
from langgraph.graph import StateGraph,START,END
from RLM.utils import create_initial_state
from typing import Any
from typing import Dict
import time


def create_rlm_graph() -> StateGraph:
    """
    Create the RLM execution graph
    
    Graph structure:
    START → root_lm_node → repl_executor_node → check_termination_node
                                                         ↓
                                              is_finished == False?
                                                    ↙         ↘
                                                  Yes         No
                                                   ↓           ↓
                                           [loop back]       [END]
    
    Args:
        llm: LangChain LLM instance (uses GPT-5-mini by default)
    
    Returns:
        Compiled StateGraph
    """
    
    # Create graph
    graph = StateGraph(RLMState)
    
    # Add nodes
    # Note: We create a partial function to pass the LLM
    from functools import partial
    
    graph.add_node("root_lm", root_lm_node)
    graph.add_node("repl_executor", repl_executor_node)
    graph.add_node("check_termination", check_termination_node)
    
    # Define edges
    graph.add_edge(START, "root_lm")
    graph.add_edge("root_lm", "repl_executor")
    graph.add_edge("repl_executor", "check_termination")
    
    # Conditional edge based on termination check
    def should_continue(state: RLMState) -> Literal["root_lm", "end"]:
        return "end" if state.is_finished else "root_lm"
    
    graph.add_conditional_edges(
        "check_termination",
        should_continue,
        {
            "end": END,
            "root_lm": "root_lm"
        }
    )
    
    # Compile and return
    return graph.compile()
class RLMGraphExecutor:
    """
    High-level interface for RLM graph execution
    
    Handles:
    - Graph creation and compilation
    - State management
    - Streaming and iteration
    - Result extraction
    """
    
    def __init__(self, model_name: str = "gpt-5-mini", verbose: bool = False):
        self.model_name = model_name
        self.verbose = verbose
        self.graph = create_rlm_graph()
    
    def execute(
        self,
        prompt: str,
        context: str,
        max_iterations: int = 10
    ) -> Dict[str, Any]:
        """
        Execute RLM completion
        
        Args:
            prompt: User question/task
            context: Long document to analyze
            max_iterations: Maximum loop iterations
        
        Returns:
            Dictionary with results and metadata
        """
        
        # Create initial state
        state = create_initial_state(prompt, context, max_iterations)
        # Execute graph
        final_state = self.graph.invoke(state)
        # final_state is now a dict because of how StateGraph returns, 
        # but we can still access it like a dict or convert back if needed.
        # LangGraph returns the full state after execution.
        
        # Extract results
        return {
            "response": final_state.get("final_answer", ""),
            "iterations": final_state.get("current_iteration", 0),
            "success": final_state.get("termination_reason") == "final_answer",
            "termination_reason": final_state.get("termination_reason"),
            "metadata": {
                "root_api_calls": final_state.get("root_api_calls", 0),
                "sub_api_calls": final_state.get("sub_api_calls", 0),
                "execution_time": time.time() - final_state.get("start_time", time.time()),
                "logs": final_state.get("execution_logs", [])
            }
        }

    def stream_execute(
        self,
        prompt: str,
        context: str,
        max_iterations: int = 10
    ):
        """
        Stream RLM execution, yielding updates at each step
        
        Yields:
            Dictionary with state after each node execution
        """
        
        state = create_initial_state(prompt, context, max_iterations)
        
        # Stream graph execution
        for event in self.graph.stream(state, mode="updates"):
            for node_name, node_state in event.items():
                yield {
                    "node": node_name,
                    "iteration": node_state.get("current_iteration", 0),
                    "is_finished": node_state.get("is_finished", False),
                    "final_answer": node_state.get("final_answer", ""),
                    "last_output": node_state.get("last_execution_output", "")
                }