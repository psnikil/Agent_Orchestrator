from typing import List, Literal, Annotated, Optional, Dict, Any
from pydantic import BaseModel, Field
import time
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class RLMState(BaseModel):
    """
    State shared across all RLM graph nodes using Pydantic BaseModel.
    """
    
    # Input
    original_prompt: str
    document_context: str | List[str]
    
    # Execution control
    current_iteration: int = 0
    max_iterations: int = 10
    
    # Generated code
    last_generated_code: str = ""
    
    # Execution results
    last_execution_output: str = ""
    last_execution_success: bool = True
    last_execution_error: str = ""
    
    # REPL namespace - accumulated variables
    repl_namespace: Dict[str, Any] = Field(default_factory=dict)
    
    # Termination
    is_finished: bool = False
    final_answer: str = ""
    termination_reason: Optional[Literal["final_answer", "max_iterations", "error"]] = None
    
    # Execution logs
    # Note: TypedDict style Annotated is used here for LangGraph compatibility in StateGraph
    messages: Annotated[List[BaseMessage], add_messages] = Field(default_factory=list)
    execution_logs: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Metadata
    root_api_calls: int = 0
    sub_api_calls: int = 0
    total_tokens: int = 0
    start_time: float = Field(default_factory=time.time)

    class Config:
        arbitrary_types_allowed = True