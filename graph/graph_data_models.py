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
    route_taken:List[str]
    human_edits:List[str]
    status:Literal["human-edit_no","human-edit_yes","error",None]
