"""
HealthDoc AI - Clinical Intelligence Platform
Main FastAPI application with LangSmith observability, request tracing, and health checks.
"""

import uuid
import time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.routes.upload import router as upload_router
from app.routes.query import router as query_router
from app.routes.graph import router as graph_router
from app.routes.dashboard import router as dashboard_router

app = FastAPI(title="HealthDoc AI", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router)
app.include_router(query_router)
app.include_router(graph_router)
app.include_router(dashboard_router)




# ─── Request ID Middleware ────────────────────────────────────────────────
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    start_time = time.time()
    
    response = await call_next(request)
    
    process_time = time.time() - start_time
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = f"{process_time:.3f}s"
    
    return response


# ─── Global Exception Handler ─────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please try again later."}
    )


# ─── Health Check ─────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    """Enhanced health check with database connection status."""
    health_status = {
        "status": "healthy",
        "version": "3.0.0",
        "checks": {}
    }
    
    # Check Neo4j
    try:
        from app.core.neo4j_db import run_query
        result = run_query("RETURN 1 AS ok")
        if result:
            health_status["checks"]["neo4j"] = "connected"
        else:
            health_status["checks"]["neo4j"] = "error"
            health_status["status"] = "degraded"
    except Exception as e:
        health_status["checks"]["neo4j"] = f"disconnected: {str(e)}"
        health_status["status"] = "degraded"
    
    # Check ChromaDB
    try:
        from app.core.chroma_db import collection
        collection.count()
        health_status["checks"]["chromadb"] = "connected"
    except Exception as e:
        health_status["checks"]["chromadb"] = f"disconnected: {str(e)}"
        health_status["status"] = "degraded"
    
    # Check Patient Memory (SQLite)
    try:
        from app.services.patient_memory import get_all_patients
        get_all_patients()
        health_status["checks"]["patient_memory"] = "connected"
    except Exception as e:
        health_status["checks"]["patient_memory"] = f"disconnected: {str(e)}"
        health_status["status"] = "degraded"
    
    # Check Ollama LLM
    try:
        from app.core.llm import llm
        health_status["checks"]["ollama"] = "configured"
    except Exception as e:
        health_status["checks"]["ollama"] = f"not configured: {str(e)}"
        health_status["status"] = "degraded"
    
    return health_status


@app.get("/")
async def root():
    return {
        "message": "HealthDoc AI System Running",
        "version": "3.0.0",
        "features": [
            "OCR with image preprocessing",
            "Medical entity extraction",
            "Neo4j knowledge graph",
            "ChromaDB vector embeddings",
            "Longitudinal patient memory",
            "Hybrid Graph RAG (vector + graph)",
            "Cross-encoder reranking",
            "Gemini Vision multimodal analysis",
            "Answer verification",
            "LangSmith observability",
            "Request tracing"
        ]
    }
