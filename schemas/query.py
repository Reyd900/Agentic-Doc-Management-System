from pydantic import BaseModel, ConfigDict
from typing import Optional, List
from uuid import UUID
from datetime import datetime

class QueryRequest(BaseModel):
    query: str
    document_ids: Optional[List[UUID]] = None
    include_research: bool = False

class Citation(BaseModel):
    document_id: UUID
    document_title: str
    page_number: Optional[int] = None
    chunk_id: Optional[UUID] = None
    excerpt: Optional[str] = None
    relevance_score: float

class QueryResponse(BaseModel):
    id: UUID
    query: str
    answer: str
    confidence: Optional[float] = None
    citations: List[Citation] = []
    response_time_ms: Optional[int] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class QueryHistoryResponse(BaseModel):
    queries: List[QueryResponse]
    total: int
    page: int
    per_page: int