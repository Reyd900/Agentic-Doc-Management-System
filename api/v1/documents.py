from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Form
from typing import Dict, Any, Optional
from schemas import DocumentResponse, DocumentListResponse, MessageResponse
from schemas.user import UserResponse
from api.deps import get_current_user, get_db_conn
from psycopg.rows import dict_row
import os
import uuid
import json
import shutil
from datetime import datetime
from agents.supervisor import supervisor_app
from agents.state import AgentState

router = APIRouter()

@router.post("/upload", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    file_name = file.filename
    file_title = os.path.splitext(file_name)[0]
    file_ext = os.path.splitext(file_name)[1].lower()
    
    unique_string = f"{current_user.id}_{file_name}"
    doc_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_string))

    upload_dir = "uploaded_files"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, f"{file_title}{file_ext}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    file_size = os.path.getsize(file_path)

    # 2. Trigger Supervisor Agent
    initial_state = AgentState(
        request_type="upload",
        user_id=str(current_user.id),
        file_path=file_path,
        status="pending",
        document_id=doc_id,
        # Init defaults
        query_id=None, query_text=None, query_embedding=None,
        search_results=None, answer=None, citations=None, error=None,
        file_type=file_ext.replace(".", ""),
        context_chunks=None, confidence=None,
        graph_image_path=None, graph_data=None
    )
    
    result = await supervisor_app.ainvoke(initial_state)
    
    if result.get("status") == "failed":
        raise HTTPException(status_code=500, detail=result.get("error", "Upload processing failed"))

    os.remove(file_path)

    graph_path = result.get("graph_image_path")
    graph_url = None
    if graph_path:
        graph_url = f"/static/graphs/{os.path.basename(graph_path)}"
    
    graph_data = result.get("graph_data")
    if graph_data:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE documents SET metadata = %s WHERE id = %s AND user_id = %s",
                (json.dumps(graph_data), doc_id, str(current_user.id))
            )
            conn.commit()
    
    return DocumentResponse(
        id=uuid.UUID(doc_id),
        title=title or file_title,
        filename=file_name,
        file_type=file_ext.replace(".", ""),
        file_size=file_size,
        status="completed",
        uploaded_at=datetime.now(),
        graph_image_url=graph_url
    )

@router.get("/{document_id}/graph", response_model=Dict[str, Any])
def get_document_graph(
    document_id: str,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    """
    Retrieves the Knowledge Graph data (nodes and relationships) for a specific document.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT metadata FROM documents WHERE id = %s AND user_id = %s",
            (document_id, str(current_user.id))
        )
        doc = cur.fetchone()
        
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Return empty dict if null
    return doc['metadata'] or {}

@router.get("", response_model=DocumentListResponse)
def list_documents(
    page: int = 1,
    per_page: int = 20,
    status: Optional[str] = None,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    offset = (page - 1) * per_page
    with conn.cursor(row_factory=dict_row) as cur:
        query = "SELECT * FROM documents WHERE user_id = %s"
        params = [str(current_user.id)]
        
        if status:
            query += " AND status = %s"
            params.append(status)
            
        query += " ORDER BY uploaded_at DESC LIMIT %s OFFSET %s"
        params.extend([per_page, offset])
        
        cur.execute(query, tuple(params))
        docs = cur.fetchall()
        
        # Get Total count
        count_query = "SELECT COUNT(*) FROM documents WHERE user_id = %s"
        count_params = [str(current_user.id)]
        if status:
            count_query += " AND status = %s"
            count_params.append(status)
            
        cur.execute(count_query, tuple(count_params))
        total = cur.fetchone()['count']

    return {
        "documents": docs,
        "total": total,
        "page": page,
        "per_page": per_page
    }

@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: str,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT * FROM documents WHERE id = %s AND user_id = %s",
            (document_id, str(current_user.id))
        )
        doc = cur.fetchone()
        
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc

@router.delete("/{document_id}", response_model=MessageResponse)
def delete_document(
    document_id: str,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM documents WHERE id = %s AND user_id = %s RETURNING id",
            (document_id, str(current_user.id))
        )
        if not cur.fetchone():
            raise HTTPException(status_code=404, detail="Document not found")
        conn.commit()
    return {"message": "Document deleted successfully"}

@router.get("/{document_id}/download")
def download_document(
    document_id: str,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    # In a real app, verify ownership, get S3/local path, and stream file
    # For MVP, assuming local storage path in DB
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT storage_path FROM documents WHERE id = %s AND user_id = %s", (document_id, str(current_user.id)))
        doc = cur.fetchone()
        
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
        
    from fastapi.responses import FileResponse
    return FileResponse(doc['storage_path'])