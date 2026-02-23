# AI Education Platform - Agentic Document Management System

A universal AI-powered digital education platform API that leverages **Langchain** and **LangGraph** for agentic workflows, **FastAPI** for the REST interface, and **RAG (Retrieval-Augmented Generation)** for intelligent document querying.

## 📂 Directory Structure

Here is an overview of the project structure:

```plaintext
.
├── agentic_memory/         # Long-term memory system for agents
│   ├── llm_controller.py   # LLM interface for memory operations
│   ├── memory_system.py    # Core memory management and retrieval logic
│   └── retrievers.py       # Vector store retrievers (ChromaDB)
├── agents/                 # LangGraph agent definitions and workflow logic
│   ├── answer_agent.py     # Generates answers using LLM
│   ├── citation_agent.py   # Adds citations to the generated answer
│   ├── search_agent.py     # Retrieves relevant context from vector DB
│   ├── supervisor.py       # Main graph definition and routing logic
│   ├── state.py            # Shared state definition (AgentState)
│   ├── tools.py            # Helper functions and tools for agents
│   └── upload_agent.py     # Handles document processing and embedding
├── api/                    # FastAPI route handlers
│   ├── v1/                 # API Version 1
│   │   ├── auth.py         # Authentication endpoints (Login/Register)
│   │   ├── documents.py    # Document upload and management endpoints
│   │   ├── queries.py      # Chat/Query endpoints
│   │   └── users.py        # User management endpoints
│   └── deps.py             # API dependencies (e.g., DB session, current user)
├── core/                   # Core application configuration
│   ├── config.py           # Environment variables and settings
│   ├── security.py         # JWT handling and password hashing
│   └── logging.py          # Logging configuration
├── models/                 # PostgreSQL ORM models
│   ├── __init__.py         # Create database tables
│   ├── document.py         # Document model
│   ├── user.py             # User model
│   ├── chunk.py            # Document chunk model
│   └── query.py            # User query and query result models
├── schemas/                # Pydantic schemas for API Request/Response validation
│   ├── document.py         # Document schemas
│   ├── query.py            # Query schemas
│   ├── user.py             # User schemas
│   ├── tools.py            # Agent tool argument schemas
│   └── response.py         # Response schemas
├── config.py               # Root configuration for LLM and Database connections
├── main.py                 # Application entry point (FastAPI app)
├── usage.py                # Example script to demonstrate API usage
├── pyproject.toml          # Project metadata and dependencies
└── uv.lock                 # Lock file for dependencies
```

## 🤖 Agentic Workflow

This system uses **Langchain** and **LangGraph** to orchestrate a multi-agent workflow. The `Supervisor` determines the path based on the user's request type.

### High-Level Flow

```mermaid
graph TB
    START[User Request] --> SUPERVISOR[Supervisor Agent]
    
    SUPERVISOR --> ROUTE{Route Decision}
    
    ROUTE -->|Upload| UPLOAD[Upload Agent]
    ROUTE -->|Query| SEARCH[Search Agent]
    
    UPLOAD --> EXTRACT[Text Extraction Tool]
    UPLOAD --> CHUNK[Chunking Tool]
    UPLOAD --> KG[KG Extraction & Visualization]
    UPLOAD --> EMBED[Embedding Tool]
    UPLOAD --> STORE[Storage Tool]
    
    SEARCH --> VECTOR_SEARCH[Vector Search Tool]
    SEARCH --> ANSWER[Answer Agent]
    
    ANSWER --> LLM[Grok LLM Tool]
    ANSWER --> RESEARCH[Tavily Research Tool]
    ANSWER --> CITATION[Citation Agent]
    
    CITATION --> FORMAT[Format Response Tool]
    
    STORE --> END[Response to User]
    FORMAT --> END

```

### 🧠 Agentic Memory

The project includes a sophisticated Agentic Memory System (agentic_memory) that provides long-term persistence and intelligent retrieval for agents.

- Memory Notes: Stores information units with rich metadata (keywords, timestamps, usage stats).
- Hybrid Retrieval: Combines BM25 (keyword matching) and Vector Search (semantic similarity via ChromaDB/SentenceTransformers) for high-recall retrieval.
- Memory Evolution: Memories can be updated, linked, and evolved over time based on new interactions.
- LLM Controller: Abstraction layer supporting OpenAI/Groq and Ollama for memory-related cognitive tasks.

### Agent Responsibilities

1.  **Supervisor (Router):** Inspects the `AgentState` to decide if the request is a document upload or a user query.
2.  **Upload Agent:** Processes uploaded files, chunks text, extracts entities/relationships to build a Knowledge Graph, generates embeddings, and stores data in Pinecone/PostgreSQL.
3.  **Search Agent:** Converts user queries into embeddings and retrieves the most relevant document chunks from the vector database.
4.  **Answer Agent:** Uses an LLM (via Groq) to generate a comprehensive answer based on the retrieved context.
5.  **Citation Agent:** Reviews the answer and appends precise citations to the source documents.

## 🚀 Getting Started

This project uses [uv](https://github.com/astral-sh/uv) for extremely fast Python package management.

### Prerequisites

-   Python 3.12+
-   PostgreSQL Database
-   Pinecone Account (for Vector DB)
-   Groq API Key (for LLM)

### Installation

1.  **Install uv** (if not already installed):

-   Windows - Open PowerShell in administrator mode and run:
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

-   macOS/Linux
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2. **Install PostgreSQL** (if not already installed):

   Download the relevant installer for your OS from the [official PostgreSQL website](https://www.enterprisedb.com/downloads/postgres-postgresql-downloads) and follow the installation instructions.

3.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd Agentic-Document-Management-System
    ```

4.  **Install dependencies:**
    ```bash
    uv sync
    ```

5.  **Environment Configuration:**
    Rename the `.env.example` file to `.env` and fill in the required environment variables (e.g., database credentials, Pinecone API key, Groq API key).

### Running the Application

Start the FastAPI server using `uv`:

```bash
uv run main.py
```

The API will be available at `http://127.0.0.1:8000`.

-   **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
-   **ReDoc:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Testing with Example Script

In a separate terminal, run the included `usage.py` script to simulate a full user flow (Register -> Login -> Upload -> Chat):

```bash
uv run usage.py
```

## 🛠️ Tech Stack

-   **Framework:** FastAPI
-   **Orchestration:** LangChain & LangGraph
-   **LLM Provider:** Groq (Llama 3 / GPT-OSS models)
-   **Vector Database:** Pinecone
-   **Database:** PostgreSQL
-   **Knowledge Graph:** NetworkX & Matplotlib
-   **Package Manager:** uv
