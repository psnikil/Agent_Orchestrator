from typing import List, TypedDict,Literal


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
    tasks:List[str]   
    route_taken:List[str]
    human_edits:List[str]
    status:Literal["plan_ready","human-edit_no","human-edit_yes","error",None]
