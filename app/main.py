from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.agent.handler import handle_chat
from app.catalog import get_catalog, set_catalog
from app.retrieval import get_retrieval_engine, set_retrieval_engine
from app.schemas import ChatRequest, ChatResponse, HealthResponse

load_dotenv()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    catalog = get_catalog()
    set_catalog(catalog)
    engine = get_retrieval_engine()
    set_retrieval_engine(engine)
    yield


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if len(request.messages) > 8:
        raise HTTPException(status_code=400, detail="Maximum 8 turns allowed")
    try:
        response = await asyncio.wait_for(
            asyncio.to_thread(handle_chat, request.messages),
            timeout=30.0,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Request timed out after 30 seconds")
    return response
