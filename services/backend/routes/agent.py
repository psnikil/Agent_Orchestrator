from services.backend.models import AgentHITLRequest
from langchain_core.messages import message_to_dict
from langchain_core.messages import BaseMessage
from langchain_core.messages import AIMessage
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
import json
import logging
import uuid
from typing import AsyncGenerator
from ..models import AgentTaskRequest
from workflows.task_decomposer import create_graph
from utils.logger import OrchestratorLogger
from langchain_core.messages import HumanMessage
from langgraph.types import Command

router = APIRouter()
logger = logging.getLogger(__name__)


orchestrator_logger = OrchestratorLogger(str(uuid.uuid4()))

# Create the graph
app = create_graph(logger=orchestrator_logger, provider='ollama')



def serialize(obj):
    if isinstance(obj, BaseMessage):
        return message_to_dict(obj)
    if isinstance(obj, list):
        return [serialize(o) for o in obj]
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    return obj
@router.post("/agent-task")
async def agent_task_endpoint(request: AgentTaskRequest):
    """Starts a langgraph app and streams responses to the user."""
    try:
        thread_id = request.thread_id or str(uuid.uuid4())
        session_id = thread_id[:8]
        
        # Prepare initial state
        initial_state = {
            "messages": [HumanMessage(content=request.query)],
            "final_goal": "", 
            "agent_context":"", 
            "current_objective": "", 
            "objectives": [],
            "completed_objectives": [],
            "route_taken": [], 
            "human_edits": [], 
            "status": None,
            "answer": "",
            "context": request.context or ""
        }
        
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 500}

        async def generate() -> AsyncGenerator[str, None]:
            try:
                # Streaming events from the graph
                async for event in app.astream_events(initial_state, version="v2", config=config):
                    kind = event["event"]
                    
                    if kind == "on_chat_model_stream":
                        content = event["data"]["chunk"].content
                        if isinstance(content, str) and content:
                            yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                        elif isinstance(content, HumanMessage) and content.content:
                            yield f"data: {json.dumps({'type': 'token', 'content': content.content})}\n\n"
                        elif isinstance(content, AIMessage) and content.content:
                            yield f"data: {json.dumps({'type': 'token', 'content': content.content})}\n\n"
                    
                    elif kind == "on_tool_start":
                        yield f"data: {json.dumps({'type': 'tool_start', 'name': event['name'], 'input': event['data'].get('input')})}\n\n"
                    
                    elif kind == "on_tool_end":
                        yield f"data: {json.dumps({'type': 'tool_end', 'name': event['name'], 'output': event['data'].get('output')})}\n\n"
                    
                    elif kind == "on_chain_end":
                        # Optionally send final state or specific output
                        output = serialize(event["data"].get("output"))
                        if event["name"] == "LangGraph": # Root chain
                            yield f"data: {json.dumps({'type': 'complete', 'output': output})}\n\n"

            except Exception as e:
                logger.error(f"Error during agent-task streaming: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        res = app.invoke(initial_state, config=config)
        return res

    except Exception as e:
        logger.error(f"Error initializing agent task: {e}")
        raise HTTPException(status_code=500, detail=str(e))
@router.post("/agent-task-hitl")
async def agent_HITL_endpoint(request: AgentHITLRequest):

    try:
        thread_id = request.thread_id 
        
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 500}

        res = app.invoke(
            Command(resume = request.user_response), config=config,
            )
        return res

    except Exception as e:
        logger.error(f"Error in HITL: {e}")
        raise HTTPException(status_code=500, detail=str(e))
