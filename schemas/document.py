from pydantic import BaseModel, ConfigDict
from typing import Optional, Dict, Any
from uuid import UUID
from datetime import datetime

class DocumentResponse(BaseModel):
    id: UUID
    title: str
    filename: str
    file_type: str
    file_size: int
    storage_path: Optional[str] = None
    status: str
    uploaded_at: datetime
    processed_at: Optional[datetime] = None
    total_pages: Optional[int] = None
    total_chunks: Optional[int] = None
    graph_image_url: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(from_attributes=True)

class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int
    page: int
    per_page: int