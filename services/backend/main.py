from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from .routes import ollama, chat, agent, db

app = FastAPI(
    title="Agent Orchestrator Backend",
    description="Backend for managing Ollama models and LangGraph agents.",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(ollama.router, tags=["ollama"])
app.include_router(chat.router, tags=["chat"])
app.include_router(agent.router, tags=["agent"])
app.include_router(db.router, tags=["db"])

@app.get("/")
async def root():
    return {"message": "Agent Orchestrator API is running on port 5000"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
