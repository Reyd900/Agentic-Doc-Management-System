import os
import uuid
import json
import time
from typing import List, Dict, Any
from datetime import datetime

from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from langchain_experimental.graph_transformers import LLMGraphTransformer
import networkx as nx
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('Agg')  # Use non-interactive backend for server environments

from config import *
from schemas.tools import *

# =========================================================
# UPLOAD AGENT TOOLS
# =========================================================

@tool(args_schema=ValidateFileToolInput)
def validate_file_tool(file_path: str) -> Dict[str, Any]:
    """Step 1 (Upload): Validates file existence, type (pdf, docx, txt), and size (<50MB).
    Args:
        file_path: Path to the file to validate.
    Returns:
        A dict with 'valid' (bool), size_mb (float), and 'extension' (str).
    """
    if not os.path.exists(file_path):
        return {"valid": False, "error": f"File not found: {file_path}"}
    
    allowed_exts = ['.pdf', '.docx', '.txt']
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in allowed_exts:
        return {"valid": False, "error": f"Invalid file type {ext}. Allowed: {allowed_exts}"}
    
    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if size_mb > 50:
        return {"valid": False, "error": f"File too large ({size_mb:.2f}MB). Max 50MB."}
        
    return {"valid": True, "size_mb": size_mb, "extension": ext}

@tool(args_schema=TextExtractionToolInput)
def text_extraction_tool(file_path: str, document_id: str) -> Dict[str, Any]:
    """Step 2 (Upload): Extracts text content from the file and stores it in memory.
    Args:
        file_path: Path to the file to extract text from.
        document_id: UUID of the document (used for memory note).
    Returns:
        A dict with 'status', 'content', 'pages', and 'memory_id' or 'error'.
    """
    try:
        if file_path.endswith(".pdf"): 
            loader = PyPDFLoader(file_path)
        elif file_path.endswith(".docx"): 
            loader = Docx2txtLoader(file_path)
        else: 
            loader = TextLoader(file_path)
        
        docs = loader.load()
        full_text = "\n".join(d.page_content for d in docs)
        pages = len(docs)
        full_text = full_text.replace('\n', '').strip()

        memory_system = get_memory_system()
        
        memory_id = memory_system.add_note(
            id=document_id,
            content=full_text,
            time=datetime.now().strftime("%Y%m%d%H%M")
        )
        
        return {
            "status": "success", 
            "content": full_text,
            "pages": pages,
            "memory_id": memory_id
        }
    
    except Exception as e:
        return {"status": "failed", "error": str(e)}

@tool(args_schema=ChunkingToolInput)
def chunking_tool(text: str) -> Dict[str, Any]:
    """Step 3 (Upload): Chunks text obtained from text extraction into 500-token segments with overlap.
    Args:
        text: The text to be chunked. This is the full text extracted from the document using the text_extraction_tool.
    Returns:
        A dict with 'status', 'total_chunks', and 'chunks' (list of strings).
    """
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.create_documents([text])
        return {
            "status": "success", 
            "total_chunks": len(chunks), 
            "chunks": [c.page_content for c in chunks]
        }
    except Exception as e:
        return {"status": "failed", "error": str(e)}
    
@tool(args_schema=KnowledgeGraphToolInput)
def knowledge_graph_tool(text: str, document_id: str) -> Dict[str, Any]:
    """
    Step 4 (Upload): Extracts a knowledge graph from the document text and saves a visualization image.
    Args:
        text: The full text content of the document.
        document_id: UUID of the document (used for filename).
    Returns:
        A dict with 'status' and 'graph_image_path' or 'error'.
    """

    try:
        llm = get_model()
        llm_transformer = LLMGraphTransformer(llm=llm)

        documents = [Document(page_content=text[:2000])] # Limit context to avoid excessive processing time
        graph_documents = llm_transformer.convert_to_graph_documents(documents)
        
        # 3. Serialize for Tool Output / Visualization
        nodes = []
        relationships = []
        
        for graph_doc in graph_documents:
            for node in graph_doc.nodes:
                nodes.append({"id": node.id, "type": node.type})
            for edge in graph_doc.relationships:
                relationships.append({
                    "source": edge.source.id,
                    "target": edge.target.id,
                    "type": edge.type
                })
        
        G = nx.DiGraph()
        
        for node in nodes:
            G.add_node(node["id"], label=node["type"])
        
        for rel in relationships:
            G.add_edge(rel["source"], rel["target"], label=rel["type"])

        # 2. Draw Graph
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, k=0.3)
        
        nx.draw(
            G, pos, 
            with_labels=True, 
            node_size=3000, 
            node_color="lightblue", 
            font_size=10, 
            font_weight="bold", 
            arrows=True,
            edge_color="gray"
        )
        
        # Draw Edge Labels
        edge_labels = nx.get_edge_attributes(G, 'label')
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red')

        # 3. Save Image
        # Ensure static directory exists
        output_dir = "static/graphs"
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"{document_id}_graph.png"
        file_path = os.path.join(output_dir, filename)
        
        plt.title(f"Knowledge Graph for Document {document_id}")
        plt.savefig(file_path, format="PNG")
        plt.close()
        
        return {
            "status": "success",
            "graph_data": {"nodes": nodes, "relationships": relationships},
            "graph_image_path": file_path
        }
    
    except Exception as e:
        return {"status": "failed", "error": str(e)}

@tool(args_schema=VectorStorageToolInput)
def vector_storage_tool(document_id: str, user_id: str, file_path: str, full_text: str, chunks: List[str], pages: int) -> Dict[str, Any]:
    """
    Step 5 (Upload): Stores document metadata/chunks in PostgreSQL, and vectors in Pinecone.
    Handles reuploads by updating document metadata and replacing chunks.
    Args:
        document_id: The unique ID for the document.
        user_id: The ID of the user uploading the document.
        file_path: The path where the file is stored.
        full_text: The full text content of the document.
        chunks: List of text chunks to be embedded and stored.
        pages: Total number of pages in the document.
    Returns:
        A dict with 'status' and 'document_id' on success, or 'error' on failure.
    """
    try:
        if not os.path.exists(file_path):
            return {"status": "failed", "error": "File path invalid"}
            
        filename = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)
        file_type = os.path.splitext(filename)[1].lower().replace('.', '')
        uploaded_at = datetime.now()
        
        # --- Database Insertions ---
        with get_pg_connection() as conn:
            with conn.cursor() as cur:
                # A. Documents Table
                cur.execute(
                    """
                    INSERT INTO documents (
                        id, user_id, title, filename, file_type, file_size, 
                        storage_path, status, total_pages, total_chunks, uploaded_at, processed_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        filename = EXCLUDED.filename, status = EXCLUDED.status,
                        total_chunks = EXCLUDED.total_chunks, processed_at = NOW()
                    """,
                    (
                        document_id, user_id, filename, filename, file_type, 
                        file_size, file_path, 'completed', pages, len(chunks), uploaded_at, uploaded_at
                    )
                )

                # B. Chunks & Pinecone Prep
                chunk_insert_data = []
                pinecone_docs = []
                current_pos = 0
                
                for i, chunk_text in enumerate(chunks):
                    start_char = full_text.find(chunk_text, current_pos)
                    if start_char == -1: 
                        start_char = current_pos
                    end_char = start_char + len(chunk_text)
                    current_pos = start_char + 1
                    
                    chunk_db_id = str(uuid.uuid4())
                    vector_id = f"{document_id}_{i}"
                    
                    # Data for PG (tuples)
                    chunk_insert_data.append((
                        chunk_db_id, document_id, chunk_text, vector_id, i, 1, start_char, end_char
                    ))

                    # Data for Pinecone
                    pinecone_docs.append(Document(
                        page_content=chunk_text,
                        metadata={
                            "document_id": document_id, "chunk_id": chunk_db_id, "user_id": user_id,
                            "chunk_index": i, "document_title": filename, "uploaded_at": uploaded_at.timestamp()
                        }
                    ))

                # 4. Batch Insert into PostgreSQL
                cur.executemany(
                    """
                    INSERT INTO chunks (id, document_id, content, vector_id, chunk_index, page_number, start_char, end_char)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    chunk_insert_data
                )
                conn.commit()

        # --- Pinecone Storage ---
        ids = [f"{document_id}_{i}" for i in range(len(chunks))]
        
        PineconeVectorStore.from_documents(
            documents=pinecone_docs,
            embedding=get_embeddings(),
            ids=ids,
            index_name=os.getenv("PINECONE_INDEX_NAME", "ai-education-embeddings")
        )
        
        return {"status": "success", "document_id": document_id}

    except Exception as e:
        return {"status": "failed", "error": str(e)}
    

# =========================================================
# SEARCH AGENT TOOLS
# =========================================================

@tool(args_schema=MemorySearchToolInput)
def memory_search_tool(query: str, document_id: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Step 1 (Search): Searches the agentic memory for relevant memories.
    Args:
        query: The search query text.
        top_k: Number of top results to return.
    Returns:
        A dict with 'status' and 'results' (list of dicts) or 'error'.
    """
    try:
        memory_system = get_memory_system()
        filter = {"id": {"$eq": document_id}}

        results = memory_system.search( 
            query=query, 
            k=top_k,
            where=filter
        )

        return {
            "status": "success",
            "results": results,
        }
    
    except Exception as e:
        return {"status": "failed", "error": str(e)}

@tool(args_schema=DocumentSearchToolInput)
def document_search_tool(query: str, user_id: str, document_id: str, query_id: str, top_k: int = 5, threshold: float = 0.7) -> str:
    """
    Step 2 (Search): Performs vector search, persists query vector, AND logs to DB.
    Args:
        doc_id: Document ID to filter search results to a specific file.
        query: The search query text.
        user_id: The ID of the user performing the search.
        query_id: The unique ID for this search query.
        top_k: Number of top results to return.
        threshold: Minimum score threshold for results.
    Returns:
        A JSON string with 'results' (list of dicts), 'vector_id', and 'max_score'.
    """
    start_time = time.time()
    try:
        embeddings = get_embeddings()
        vectorstore = PineconeVectorStore(
            index_name=os.getenv("PINECONE_INDEX_NAME", "ai-education-embeddings"), 
            embedding=embeddings
        )
        
        # 2. Construct Filter & Search
        # Base filter: user_id and document id
        filter_criteria = {"user_id": {"$eq": user_id}, "document_id": {"$eq": document_id}}

        results = vectorstore.similarity_search_with_score(
            query=query,
            k=top_k,
            filter=filter_criteria
        )
        
        valid_results = []
        max_score = 0.0
        query_results_entries = []
        rank = 1
        
        # 3. Process Results
        for doc, score in results:
            if score > max_score: 
                max_score = float(score)
            
            if score >= threshold:
                valid_results.append({
                    "chunk_content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)
                })
                
                # Prepare DB Entry
                chunk_id = doc.metadata.get("chunk_id")
                found_doc_id = doc.metadata.get("document_id")
                
                if chunk_id and found_doc_id:
                    # Using 5 values to match the INSERT statement below (ID is auto-generated)
                    query_results_entries.append((
                        query_id,
                        found_doc_id,
                        chunk_id,
                        float(score),
                        rank
                    ))
                    rank += 1
                
        elapsed_ms = int((time.time() - start_time) * 1000)

        # 5. DB Logging
        with get_pg_connection() as conn:
            with conn.cursor() as cur:
                # Log Query
                cur.execute(
                    """
                    INSERT INTO queries (id, user_id, query_text, query_embedding_id, created_at, response_time_ms, confidence_score)
                    VALUES (%s, %s, %s, %s, NOW(), %s, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (query_id, user_id, query, query_id, elapsed_ms, max_score)
                )
                
                # Log Hits
                if query_results_entries:
                    cur.executemany(
                        """
                        INSERT INTO query_results (
                            query_id, document_id, chunk_id, relevance_score, rank_position
                        ) VALUES (%s, %s, %s, %s, %s)
                        """,
                        query_results_entries
                    )
                conn.commit()
        
        return {
            "status": "success",
            "results": valid_results,
            "vector_id": query_id,
            "max_score": max_score
        }
        
    except Exception as e:
        return {"status": "failed", "error": e}

@tool(args_schema=DatabaseQueryToolInput)
def database_query_tool(chunk_ids: List[str]) -> str:
    """Step 3 (Search): Retrieve full content. Returns JSON string.
    Args:
        chunk_ids: List of document chunk IDs to retrieve content for.
    Returns:
        A JSON string mapping document IDs to their full content.
    """
    context_map = {}
    if not chunk_ids: 
        return "{}"
    try:
        with get_pg_connection() as conn:
            with conn.cursor() as cur:
                query = "SELECT id, content FROM chunks WHERE id = ANY(%s::uuid[])"
                cur.execute(query, (chunk_ids,))
                for doc_id, content in cur.fetchall():
                    context_map[doc_id] = content
        return context_map
    except Exception as e:
        return json.dumps({"error": str(e)})

# =========================================================
# ANSWER AGENT TOOLS
# =========================================================

@tool(args_schema=TavilyResearchToolInput)
def tavily_research_tool(query: str) -> Dict[str, Any]:
    """
    Performs external fact-checking/research.
    
    Args:
        query: The research query text.
    
    Returns:
        A dict with research results or 'error'.
    """
    tavily = TavilySearch(max_results=3)
    try:
        return tavily.invoke(query)
    except Exception as e:
        return {"error": str(e)}

# =========================================================
# CITATION AGENT TOOLS
# =========================================================

@tool(args_schema=ProcessCitationsToolInput)
def process_citations_tool(answer: str, context_chunks: List[Dict]) -> Dict[str, Any]:
    """
    Combines citation extraction and formatting into a single step.
    
    Args:
        answer: The answer text generated by the LLM.
        context_chunks: A list of context chunk dicts used for citation extraction.
        
    Returns:
        A dictionary containing:
        - "final_answer": The original answer appended with the formatted references.
        - "citations": A list of structured citation dictionaries (for DB/API).
    """
    try:
        chunks = context_chunks

        citations_list = []
        formatted_references = []
        seen_entries = set() # Deduplication key: (document_id, content snippet)
        rank = 1

        # 1. Iterate, Extract, and Format
        for chunk in chunks:
            # A. Extract Metadata
            meta = chunk.get('metadata')
            if not meta: 
                continue
            
            doc_id = meta.get('document_id')
            content = chunk.get('content') or chunk.get('chunk_content') or ''
            
            # B. Deduplication
            # Ensure we don't cite the same page of the same document multiple times
            unique_key = (doc_id, content[:30])  # Using content snippet for uniqueness
            if unique_key in seen_entries:
                continue
            
            # C. Content Preparation
            title = meta.get('filename') or meta.get('document_title') or "Unknown Title"
            content = content.replace('\n', ' ').strip()
            score = chunk.get('score', 0.95)
            page = meta.get('page_number', 1)

            # D. Build Structured Citation (For DB/API)
            citation_entry = {
                "document_id": doc_id,
                "relevance_score": score,
                "snippet": content, # Full content for DB
                "document_title": title,
                "page_number": page
            }
            
            # E. Build Formatted String (For User Display)
            citation_str = (
                f"[{rank}] {title}\n"
                f"    Page: {page}\n"
                f"    Excerpt: \"{content}...\"\n"
                f"    Relevance: {float(score):.2f}"
            )

            # F. Commit
            citations_list.append(citation_entry)
            formatted_references.append(citation_str)
            seen_entries.add(unique_key)
            rank += 1

        # 2. Construct Final Output
        references_section = ""
        if formatted_references:
            references_section = "\n\n**References:**\n" + "\n".join(formatted_references)
        
        final_answer_text = answer + references_section

        # Return as JSON string for the Agent/Tool protocol
        return json.dumps({
            "final_answer": final_answer_text,
            "citations": citations_list
        })

    except Exception as e:
        # Fallback in case of critical error
        return json.dumps({
            "final_answer": answer + f"\n[System Error Processing Citations: {str(e)}]",
            "citations": []
        })