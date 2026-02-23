from fastapi import APIRouter, Depends, HTTPException
from schemas.query import QueryRequest, QueryResponse, QueryHistoryResponse
from schemas.user import UserResponse
from api.deps import get_current_user, get_db_conn
from psycopg.rows import dict_row
from agents.supervisor import supervisor_app
from agents.state import AgentState
import uuid
from datetime import datetime
import time

router = APIRouter()

@router.post("", response_model=QueryResponse)
async def ask_question(
    request: QueryRequest,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    """
    Processes a user query via the AI Agent system.
    """
    start_time = time.time()
    
    # 1. Generate Query ID UPFRONT
    # We must pass this to the agent so the search tool can use it for the DB primary key.
    query_id = str(uuid.uuid4())

    doc_id = None
    if request.document_ids and len(request.document_ids) > 0:
        doc_id = str(request.document_ids[0])
    
    # 2. Initialize Agent State
    # We inject query_id into the state so the Search Agent can access it.
    initial_state = AgentState(
        request_type="query",
        user_id=str(current_user.id),
        query_id=query_id,  # <--- CRITICAL FIX: Pass ID to agent
        query_text=request.query,
        status="pending",
        document_id=doc_id,
        # Init defaults
        file_path=None, file_type=None,
        query_embedding=None, search_results=None, context_chunks=None,
        answer=None, citations=None, confidence=None, error=None
    )
    
    # 3. Invoke Agent Graph
    try:
        result = await supervisor_app.ainvoke(initial_state)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")
    
    if result.get("status") == "failed":
        raise HTTPException(status_code=500, detail=result.get("error", "Query processing failed"))
    

    elapsed_ms = int((time.time() - start_time) * 1000)
    
    # 4. Return Response
    # CRITICAL FIX: Use the SAME query_id we generated at the start.
    # Handle 'confidence' being None to prevent Pydantic 500 errors.
    return QueryResponse(
        id=uuid.UUID(query_id),
        query=request.query,
        answer=result.get("answer", "No answer generated"),
        confidence=result.get("confidence") or 0.0, # Fix: Default to 0.0 if None
        citations=result.get("citations", []),
        response_time_ms=elapsed_ms,
        created_at=datetime.now()
    )

@router.get("", response_model=QueryHistoryResponse)
def get_query_history(
    page: int = 1,
    per_page: int = 20,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    offset = (page - 1) * per_page
    with conn.cursor(row_factory=dict_row) as cur:
        # Fetch queries
        cur.execute(
            """
            SELECT id, query_text as query, response_time_ms, confidence_score as confidence, created_at
            FROM queries
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT %s OFFSET %s
            """, 
            (str(current_user.id), per_page, offset)
        )
        queries = cur.fetchall()
        
        # Get Total
        cur.execute("SELECT COUNT(*) FROM queries WHERE user_id = %s", (str(current_user.id),))
        total = cur.fetchone()['count']
        
    formatted_queries = []
    for q in queries:
        formatted_queries.append(QueryResponse(
            id=q['id'],
            query=q['query'],
            answer="[See Detail View]", # List view optimization
            confidence=q['confidence'] or 0.0, # Safety default
            response_time_ms=q['response_time_ms'],
            created_at=q['created_at']
        ))

    return {
        "queries": formatted_queries,
        "total": total,
        "page": page,
        "per_page": per_page
    }

@router.get("/{query_id}", response_model=QueryResponse)
def get_query_detail(
    query_id: str,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    with conn.cursor(row_factory=dict_row) as cur:
        # Check if query exists. 
        # Note: The tool should have inserted the record. 
        # If 'query_results' table exists (from previous schema versions), join it.
        # Otherwise, assume answer/citations might be stored in a unified way or just return query info.
        cur.execute(
            """
            SELECT id, query_text as query, response_time_ms, confidence_score as confidence, created_at
            FROM queries
            WHERE id = %s AND user_id = %s
            """,
            (query_id, str(current_user.id))
        )
        q = cur.fetchone()

    if not q:
        raise HTTPException(status_code=404, detail="Query not found")

    return QueryResponse(
        id=q['id'],
        query=q['query'],
        answer="Details available via agent logs", # Placeholder if answer isn't in 'queries' table
        confidence=q['confidence'] or 0.0,
        response_time_ms=q['response_time_ms'],
        citations=[], # Populate if you have a citations table
        created_at=q['created_at']
    )