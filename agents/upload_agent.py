import json
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage
from config import get_model
from .state import AgentState
from .tools import (
    validate_file_tool, 
    text_extraction_tool, 
    chunking_tool, 
    knowledge_graph_tool,
    vector_storage_tool 
)

model = get_model()

tools = [
    validate_file_tool, 
    text_extraction_tool, 
    chunking_tool, 
    knowledge_graph_tool,
    vector_storage_tool
]

SYSTEM_PROMPT = """You are a Document Processing Specialist. Follow this strict process:
1. **Validate**: Check file type/size.
2. **Extract**: Get text content and store to agentic memory.
3. **Chunk**: Split text. Ensure that the complete output of the text extraction tool is utilized in chunking.
4. **Graph**: Build knowledge graph from texts. Use the output from the text extraction tool. Ensure that the complete output
    of the text extraction tool is utilized in building the knowledge graph.
5. **Store**: Persist metadata and vectors using `vector_storage_tool` Use the output from the text extraction tool and chunking tool.

If any step fails, stop.

**Output Format**:
Return ONLY a valid JSON string:
{"document_id": "...", "total_chunks": 10, "graph_image": "path/to/img.png", "status": "completed"}
"""

agent_runner = create_agent(
    model=model,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

def upload_agent_node(state: AgentState) -> AgentState:
    file_path = state.get("file_path")
    user_id = state.get("user_id")
    document_id = state.get("document_id")
    
    prompt = (
        f"Process this file: {file_path}. "
        f"The User ID is: {user_id}."
        f"The document ID is: {document_id}."
    )
    
    # Defaults
    status = "failed"
    total_chunks = 0
    graph_object = None
    graph_image = None
    graph_data = None
    
    try:
        response = agent_runner.invoke({
            "messages": [HumanMessage(content=prompt)]
        })
        
        last_msg = response["messages"][-1].content
        
        # Parse the JSON output enforced by the prompt
        try:
            for msg in response.get("messages", []):
                if isinstance(msg, ToolMessage):
                    if msg.name == "vector_storage_tool":
                        data = json.loads(msg.content)
                
                        status = data.get("status", "failed")
                    
                    elif msg.name == "chunking_tool":
                        data = json.loads(msg.content)
                        total_chunks = data.get("total_chunks", 0)
                    
                    elif msg.name == "knowledge_graph_tool":
                        graph_object = json.loads(msg.content)
                        graph_data = graph_object.get("graph_data")
                        graph_image = graph_object.get("graph_image_path")
                
        except json.JSONDecodeError:
            # Fallback if Agent fails to output strict JSON
            if "completed" in last_msg.lower():
                status = "completed"
            
    except Exception as e:
        status = "failed"
        last_msg = str(e)
    
    return {
        **state,
        "status": status,
        "graph_image_path": graph_image,
        "graph_data": graph_data,
        "total_chunks": total_chunks,  # Not in main state definition but useful for tracking
        "answer": last_msg # Log raw output
    }