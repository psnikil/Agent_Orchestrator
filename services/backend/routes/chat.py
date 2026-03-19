from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
import json
import logging
import asyncio
from typing import AsyncGenerator
from ..models import ChatRequest
from services.llm_client.llm_client import LLMClient

router = APIRouter()
logger = logging.getLogger(__name__)

llm_client = LLMClient()

@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """Basic chat with an LLM using streaming."""
    try:
        # Initialize the model using the client abstraction
        llm = llm_client.init_ollama(
            provider="ollama",
            model=request.model_name,
            streaming=True
        )

        async def generate() -> AsyncGenerator[str, None]:
            try:
                # Assuming the LLM (ChatOllama) supports astream
                async for chunk in llm.astream(request.query):
                    if chunk.content:
                        yield f"data: {json.dumps({'token': chunk.content})}\n\n"
            except Exception as e:
                logger.error(f"Error during chat streaming: {e}")
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    except Exception as e:
        logger.error(f"Error initializing chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))
