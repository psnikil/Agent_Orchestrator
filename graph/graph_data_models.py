from typing import List, TypedDict,Literal
from services.ollama_data_models import OrchDecompose


class GraphState(TypedDict):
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
    route_taken:List[str]
    human_edits:List[str]
    status:Literal["plan_ready","human-edit_no","human-edit_yes","error",None]
