from pydantic import BaseModel
from typing import List, Optional, Any, Dict

class ChatRequest(BaseModel):
    query: str
    model_name: Optional[str] = "llama3.1:8b"
    context: Optional[str] = ""

class AgentTaskRequest(BaseModel):
    query: str
    model_name: Optional[str] = "llama3.1:8b"
    context: Optional[str] = ""
    thread_id: str

class AgentHITLRequest(BaseModel):
    thread_id: str
    user_response: str

class OllamaModel(BaseModel):
    name: str
    size: int
    modified_at: str
    digest: str

class OllamaModelResponse(BaseModel):
    models: List[OllamaModel]
    message: Optional[str] = None

class StatusResponse(BaseModel):
    status: str
    message: str
