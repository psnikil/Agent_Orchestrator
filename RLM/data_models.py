
from langchain_core.tracers.root_listeners import AsyncListener
from typing import List, TypedDict, Literal, Annotated, Optional, Dict, Any
from dataclasses import dataclass, field
import re
import time

from langgraph.graph.message import add_messages,MessagesState

@dataclass
class RLMState(MessagesState, total=False):
    """
    State shared across all RLM graph nodes
    
    This TypedDict defines the complete state that flows through the graph,
    allowing explicit state management and easy serialization/debugging.
    """
    
    # Input
    original_prompt: str
    document_context: str
    
    # Execution control
    current_iteration: int
    max_iterations: int
    
    # Generated code
    last_generated_code: str
    
    # Execution results
    last_execution_output: str
    last_execution_success: bool
    last_execution_error: str
    
    # REPL namespace - accumulated variables
    repl_namespace: Dict[str, Any]
    
    # Termination
    is_finished: bool
    final_answer: str
    termination_reason: Literal["final_answer", "max_iterations", "error", None]
    
    # Execution logs
    execution_logs: Annotated[List[Dict[str, Any]], add_messages]
    
    # Metadata
    root_api_calls: int
    sub_api_calls: int
    total_tokens: int
    start_time: float

    # def create_initial_state(
    #     prompt: str,
    #     context: str,
    #     max_iterations: int = 10
    #     ) -> RLMState:
    #         """Create initial RLMState for graph execution"""
    #     return RLMState(
    #         original_prompt=prompt,
    #         document_context=context,
    #         current_iteration=0,
    #         max_iterations=max_iterations,
    #         last_generated_code="",
    #         last_execution_output="",
    #         last_execution_success=True,
    #         last_execution_error="",
    #         repl_namespace={},
    #         is_finished=False,
    #         final_answer="",
    #         termination_reason="",
    #         execution_logs=[],
    #         root_api_calls=0,
    #         sub_api_calls=0,
    #         total_tokens=0,
    #         start_time=time.time()
    #     )