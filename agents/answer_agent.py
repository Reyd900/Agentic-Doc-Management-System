import json
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from config import get_model
from .state import AgentState
from .tools import (    
    tavily_research_tool
)

model = get_model()

tools = [
    tavily_research_tool,
]

SYSTEM_PROMPT = f"""
    You are a research specialist tasked with answering user queries based on provided context chunks.
    Follow these steps strictly:
    Use the tavily_research_tool to gather additional information if needed.

    Provide a clear and concise answer.
    Do not include any markdown formatting or extra commentary.
"""

agent_runner = create_agent(
    model=model,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)

def answer_agent_node(state: AgentState) -> AgentState:
    query = state.get("query_text")
    # Input: Search results from Search Agent
    search_results = state.get("search_results", [])
    
    # Flatten context for the prompt
    context_chunks = []
    for r in search_results:
        if isinstance(r, dict):
            # Prefer content, fallback to chunk_content
            content = r.get("content") or r.get("chunk_content") or ""
            context_chunks.append(content)
        else:
            context_chunks.append(str(r))


    answer = ""
    tavily_results = None
    
    user_input = (
        f"Answer the query: '{query}' using the following context chunks: "
        f"{context_chunks}"
    )

    response = agent_runner.invoke({
        "messages": [HumanMessage(content=user_input)]  
    })

    for msg in response.get("messages", []):
        if isinstance(msg, AIMessage):
            if not msg.content:
                continue
            answer = msg.content

        elif isinstance(msg, ToolMessage) and msg.name == "tavily_research_tool":
            if not msg.content:
                continue
            tavily_results = json.loads(msg.content)
            print("Tavily Research Tool Output in Answer Agent:", tavily_results)

    return {
        **state,
        "tavily_results": tavily_results,
        "answer": answer,
    }