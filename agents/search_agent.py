import json
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage
from config import get_model
from .state import AgentState
from .tools import (
    memory_search_tool,
    document_search_tool,
    database_query_tool
)

model = get_model()

tools = [
    memory_search_tool,
    document_search_tool,
    database_query_tool
]

SYSTEM_PROMPT = """You are a Research Specialist. 
1. Use `memory_search_tool` to find relevant high-level memories related to the user's query.
2. Use `document_search_tool` to find relevant document chunks using the user's query, query_id, user_id and document_id.
3. Use `database_query_tool` to get the full chunks from PostgreSQL using the chunk IDs obtained from the previous step.
4. Return the search results found.
5. Ensure that the output is in a list of JSON format, where each key is in double quotes to adhere to JSON standards.
"""

agent_runner = create_agent(
    model=model,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

def search_agent_node(state: AgentState) -> AgentState:
    query = state.get("query_text")
    user_id = state.get("user_id")
    document_id = state.get("document_id")
    query_id = state.get("query_id")
    
    user_input = (
        f"Find relevant document chunks for: '{query} with query_id {query_id}'. "
        f"Filter results for user_id: {user_id} and document_id: {document_id}. "
    )
    
    vector_id = None
    max_score = 0.0
    search_results = []
    memory_data = []
    status = "pending"

    try:
        response = agent_runner.invoke({
            "messages": [HumanMessage(content=user_input)]
        })
        
        # Extract structured data from the tool output
        for msg in response.get("messages", []):
            if isinstance(msg, ToolMessage):
                if msg.name == "document_search_tool":
                    data = json.loads(msg.content)
                    status = data.get("status", "failed")
                    search_results = data.get("results", [])
                    vector_id = data.get("vector_id")
                    max_score = data.get("max_score", 0.0)
                
                elif msg.name == "memory_search_tool":
                    memory_data = msg.content
                    
    except Exception:
        status = "failed"

    for res in search_results:
        res['chunk_content'] = (res.get('chunk_content', '') or res.get('content', '').replace('\n', ' ').strip())

    return {
        **state,
        "status": status,
        "memory_results": memory_data,
        "search_results": search_results, # Used as input for Answer & Citation agents
        "document_id": vector_id,         # Passed to DB as query_embedding_id
        "confidence": max_score           # Passed to DB
    }