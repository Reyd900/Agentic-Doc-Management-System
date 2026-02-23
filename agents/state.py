from typing import TypedDict, List, Optional, Dict

class AgentState(TypedDict):
    """Shared state across all agents"""
    # Request info
    request_type: str          # "upload" or "query"
    user_id: str               # UUID of user
    
    # Upload specific
    file_path: Optional[str]
    file_type: Optional[str]
    document_id: str          # UUID of the document

    # Graph specific
    graph_image_path: Optional[str] # Path to the generated visualization
    graph_data: Optional[Dict]      # JSON representation of nodes/edges
    
    # Query specific
    query_id: str              # UUID of the query
    query_text: Optional[str]
    query_embedding: Optional[List[float]]
    search_results: Optional[List[Dict]]
    context_chunks: Optional[List[str]]
    tavily_results: Optional[Dict]

    # Memory specific
    memory_results: Optional[List[Dict]]
    
    # Response
    query_embedding: Optional[List[float]]
    search_results: Optional[List[Dict]]
    context_chunks: Optional[List[str]]
    
    # Response
    answer: Optional[str]
    citations: Optional[List[Dict]]
    confidence: Optional[float]
    
    # Error handling
    error: Optional[str]
    status: str                # "pending", "processing", "completed", "failed"