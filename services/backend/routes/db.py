from fastapi import APIRouter
from ..models import StatusResponse

router = APIRouter()

@router.get("/db", response_model=StatusResponse)
async def db_health_check():
    """Placeholder for database health check."""
    return StatusResponse(status="ok", message="Database service is up and running.")
