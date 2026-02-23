import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

def create_pinecone_index():
    """Creates a Pinecone index if it does not already exist."""

    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    dimension = 1024

    if not api_key or not index_name:
        raise ValueError("PINECONE_API_KEY and PINECONE_INDEX_NAME must be set in .env file.")

    pc = Pinecone(api_key=api_key)
    existing_indexes = [i.name for i in pc.list_indexes()]

    if index_name in existing_indexes:
        print(f"✅ Pinecone index '{index_name}' already exists. No action taken.")
        return
    
    try:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        while not pc.describe_index(index_name).status.ready:
            time.sleep(1)
        
        print(f"✅ Index '{index_name}' created successfully and is ready.")
        
    except Exception as e:
        print(f"❌ Failed to create index: {str(e)}")

if __name__ == "__main__":
    create_pinecone_index()