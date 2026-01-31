from pydantic import BaseModel, Field
from typing import Annotated, List, Union, TypedDict,Literal


class OrchRouteQuery(BaseModel):
    """Orchestrator Router
    Route a user query to the most relevant Option out of the given:
        * more_info
        * decompose
    """

    route: Literal["more_info", "decompose"] = Field(
        ...,
        description="Decide whether to require more information based on the user query ('more_info'), or to 'decompose' if the query contains enough information to proceed with the task.",
    )

class OrchDecompose(BaseModel):
    """Orchestrator Decompose
    Decompose a user query into a list of subtasks , inlclude the context and objective"""

    query:str
    subtasks:List[str]
    context:str
    objective:str