import os
import psycopg
from core.config import settings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeEmbeddings
from agentic_memory.memory_system import AgenticMemorySystem

load_dotenv()

def get_model():
    """
    Returns the ChatOpenAI instance configured for Groq.
    Using environment variables directly or via settings.
    """
    return ChatOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY"),
        model="openai/gpt-oss-20b",    # llama-3.3-70b-versatile, meta-llama/llama-4-scout-17b-16e-instruct, openai/gpt-oss-20b
        temperature=0,
    )

def get_embeddings():
    """Returns the Pinecone Embeddings model."""
    return PineconeEmbeddings(model="multilingual-e5-large")

def get_pg_connection():
    """Establishes and returns a PostgreSQL database connection."""
    return psycopg.connect(settings.DATABASE_URL)

def get_memory_system():
    """Initializes and returns the AgenticMemorySystem."""
    return AgenticMemorySystem(
        model_name='all-MiniLM-L6-v2',  
        llm_backend="groq",           
        llm_model="llama-3.3-70b-versatile"
    )