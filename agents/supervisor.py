from typing import Literal
from langgraph.graph import StateGraph, END

# Import the shared state definition
from .state import AgentState

# Import agent nodes
from .upload_agent import upload_agent_node
from .search_agent import search_agent_node
from .answer_agent import answer_agent_node
from .citation_agent import citation_agent_node

def route_request(state: AgentState) -> Literal["upload_agent", "search_agent", "__end__"]:
    """
    Routing logic to determine the entry point of the graph.
    Based on the 'request_type' in the state.
    """
    request_type = state.get("request_type")
    
    if request_type == "upload":
        return "upload_agent"
    elif request_type == "query":
        return "search_agent"
    else:
        return END

def create_supervisor_graph():
    """
    Constructs the Supervisor Agent graph using LangGraph.
    
    Flows:
    1. Upload: Start -> Supervisor Route -> Upload Agent -> End
    2. Query:  Start -> Supervisor Route -> Search Agent -> Answer Agent -> Citation Agent -> End
    """
    # Initialize the graph with the typed state
    workflow = StateGraph(AgentState)

    # 1. Add Nodes
    workflow.add_node("upload_agent", upload_agent_node)
    workflow.add_node("search_agent", search_agent_node)
    workflow.add_node("answer_agent", answer_agent_node)
    workflow.add_node("citation_agent", citation_agent_node)

    # 2. Define Entry Point (Routing Logic)
    workflow.set_conditional_entry_point(
        route_request,
        path_map={
            "upload_agent": "upload_agent",
            "search_agent": "search_agent",
            END: END
        }
    )

    # 3. Define Edges (Workflow Logic)
    
    # Path A: Upload Flow
    workflow.add_edge("upload_agent", END)

    # Path B: Query Flow (RAG Pipeline)
    workflow.add_edge("search_agent", "answer_agent")
    workflow.add_edge("answer_agent", "citation_agent")
    workflow.add_edge("citation_agent", END)

    # 4. Compile
    return workflow.compile()

# Global runnable instance
supervisor_app = create_supervisor_graph()