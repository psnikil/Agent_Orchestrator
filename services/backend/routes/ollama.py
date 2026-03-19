from fastapi import APIRouter, HTTPException
import httpx
import logging
from ..models import OllamaModelResponse, OllamaModel

router = APIRouter()
logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/tags"

@router.get("/ollama-models", response_model=OllamaModelResponse)
async def get_ollama_models():
    """Returns a list of ollama models downloaded on the system."""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(OLLAMA_URL, timeout=5.0)
            
            if response.status_code != 200:
                return OllamaModelResponse(models=[], message="Failed to reach Ollama service.")
            
            data = response.json()
            models_data = data.get("models", [])
            
            if not models_data:
                return OllamaModelResponse(models=[], message="No models downloaded yet.")
            
            models = [
                OllamaModel(
                    name=m["name"],
                    size=m["size"],
                    modified_at=m["modified_at"],
                    digest=m["digest"]
                ) for m in models_data
            ]
            return OllamaModelResponse(models=models)
            
    except httpx.ConnectError:
        return OllamaModelResponse(models=[], message="Ollama is not running or not installed.")
    except Exception as e:
        logger.error(f"Error fetching Ollama models: {e}")
        raise HTTPException(status_code=500, detail=str(e))
