from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

# Import Core Settings
from core.config import settings

# Import API Routers
from api.v1 import auth, documents, queries, users

# Initialize FastAPI App
app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Universal AI-Powered Digital Education Platform API",
    version="1.0.0",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Configuration
# In production, replace ["*"] with your frontend domain (e.g., ["http://localhost:5173"])
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# Router Registration
# ---------------------------------------------------------

# Authentication: /api/v1/auth
app.include_router(
    auth.router, 
    prefix=f"{settings.API_V1_STR}/auth", 
    tags=["Authentication"]
)

# Documents: /api/v1/documents
app.include_router(
    documents.router, 
    prefix=f"{settings.API_V1_STR}/documents", 
    tags=["Documents"]
)

# Queries: /api/v1/query
# Note: Using /query (singular) to match the primary 'POST /query' requirement.
# Get History will be available at 'GET /api/v1/query'
app.include_router(
    queries.router, 
    prefix=f"{settings.API_V1_STR}/query", 
    tags=["Queries"]
)

# Users: /api/v1/users
app.include_router(
    users.router, 
    prefix=f"{settings.API_V1_STR}/users", 
    tags=["Users"]
)

os.makedirs("static/graphs", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------------------------------------
# Root / Health Check
# ---------------------------------------------------------
@app.get("/")
async def root():
    """Health check endpoint to verify API is running."""
    return {
        "message": f"Welcome to {settings.PROJECT_NAME} API",
        "status": "running",
        "version": "1.0.0",
        "docs": "/docs"
    }

# ---------------------------------------------------------
# Application Runner
# ---------------------------------------------------------
if __name__ == "__main__":
    # Run the application using Uvicorn
    # host="0.0.0.0" makes it accessible from other machines/containers
    uvicorn.run(
        "main:app", 
        host="127.0.0.1", 
        port=8000, 
        reload=True  # Auto-reload on code changes (Development only)
    )