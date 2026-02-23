import json
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage
from config import get_model, get_pg_connection
from .state import AgentState
from .tools import (
    process_citations_tool,
)

model = get_model()

# Tools required for the Citation workflow
tools = [
    process_citations_tool
]

SYSTEM_PROMPT = """You are a Citation Auditor. 
Your ONLY task is to call the `process_citations_tool` with the provided `Answer` and `Context Chunks`.
Ensure that the answer and context chunks are passed exactly as provided without any modifications.
Do not add any extra slashes, newlines, or escape characters anywhere.
Ensure that the inputs to the tool are clean and properly formatted.
"""

agent_runner = create_agent(
    model=model,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

def citation_agent_node(state: AgentState) -> AgentState:
    answer = state.get("answer", "")
    search_results = state.get("search_results", [])

    user_input = (
        f"Answer: {answer}\n"
        f"Context Chunks: {search_results}\n"
    )
    
    api_citations = []
    final_answer = answer
    status = "pending"

    try:
        # Run the agent
        response = agent_runner.invoke({
            "messages": [HumanMessage(content=user_input)]
        })
        
        # 1. Capture Final Text Output (Answer + Citations)
        if response.get("messages"):
            final_answer = response["messages"][-1].content
            status = "completed"

        # 2. Capture Structured Data from Tool Execution History
        # We iterate through messages to find the output of 'process_citations_tool'
        # This provides the clean List of source documents for the API response.
        for msg in response.get("messages", []):
            if isinstance(msg, ToolMessage) and msg.name == "process_citations_tool":
                try:
                    # The tool returns the dictionary with both answer and structured data
                    data = json.loads(msg.content)
                    final_answer = data.get("final_answer", answer)
                    api_citations = data.get("citations", [])
                    status = "completed"
                except Exception as e:
                    print(f"Error parsing merged tool output: {e}")

    except Exception as e:
        final_answer = f"{answer}\n\n[System Error: Failed to generate citations: {str(e)}]"
        status = "failed"

    with get_pg_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE query_results
                SET answer_text = %s, citations = %s
                WHERE query_id = %s::uuid
                """,
                (final_answer, json.dumps(api_citations), state.get("query_id"))
            )

    return {
        **state,
        "answer": final_answer,
        "status": status,
        "citations": api_citations # Populates the structured API field
    }