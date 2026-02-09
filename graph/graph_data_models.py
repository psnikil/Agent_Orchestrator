from typing import List, TypedDict, Literal, Annotated
from services.ollama_data_models import OrchDecompose
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages,MessagesState


class GraphState(MessagesState):
    """
    Represents the state of our graph.

    Attributes:
        query: query
        generation: LLM generation
        documents: list of documents
    """

    query:str
    context:str
    generation:str
    agent_data:OrchDecompose
    agent_objective:str
    completed_objectives:List[str]
    route_taken:List[str]
    human_edits:List[str]
    status:Literal["plan_ready","human-edit_no","human-edit_yes","error",None]
    agent_loops:int #debug variable

class ReActState(MessagesState):
    """
    State for the ReAct agent.
    """
    # messages: Annotated[List[BaseMessage], add_messages]
    context: str
    task: str
    objective: str
    previous_tasks: List[str]
    tasks_completed: List[str]
    iterations: int
    max_iterations: int

