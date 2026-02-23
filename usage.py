import requests
import psycopg
import sys

from config import settings
from models import create_tables
from utils.embeddings import create_pinecone_index

BASE_URL = "http://localhost:8000/api/v1"
SERVER_URL = "http://localhost:8000"

def check_and_create_tables():
    """
    Connects to the database to check if the 'users' table exists.
    If not, it calls the create_tables() function from models/__init__.py.
    """
    print("--- Database Check ---")
    try:
        # Connect directly using the settings to check existence
        conn = psycopg.connect(settings.DATABASE_URL)
        cur = conn.cursor()
        
        # Check if 'users' table exists in the public schema
        cur.execute("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'users');")
        exists = cur.fetchone()[0]
        
        cur.close()
        conn.close()
        
        if not exists:
            print("⚠️ Tables not found. Initializing database...")
            create_tables()
            print("✅ Database initialized.")
        else:
            print("✅ Database tables already exist.")
            
    except Exception as e:
        print(f"❌ Database check failed: {e}")
        print("   Ensure PostgreSQL is running and credentials in .env are correct.")
        sys.exit(1)

def main():

    check_and_create_tables()

    print("\n--- Pinecone Index Setup ---")
    create_pinecone_index()

    # 1. Register & Login
    print("\n--- Authentication ---")
    email = "user@example.com"
    password = "string"

    # Register (ignore error if exists)
    try:
        requests.post(f"{BASE_URL}/auth/register", json={"email": email, "password": password, "full_name": "string"})
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the API. Is the server running?")
        return

    # Login
    login_resp = requests.post(f"{BASE_URL}/auth/login", json={"email": email, "password": password})
    if login_resp.status_code != 200:
        print(f"Login failed: {login_resp.text}")
        return

    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    print("✅ Logged in")

    # 2. Upload Document
    print("\n--- Document Upload ---")
    filename = input("\nEnter the filepath to upload: ") # Ensure this file exists in your directory
    try:
        files = {'file': open(filename, 'rb')}
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return

    print("⏳ Uploading and processing (this may take a moment)...")
    upload_resp = requests.post(f"{BASE_URL}/documents/upload", headers=headers, files=files)
    
    if upload_resp.status_code != 201 and upload_resp.status_code != 200:
        print(f"Upload failed: {upload_resp.text}")
        return

    upload_data = upload_resp.json()
    doc_id = upload_data["id"]
    print(f"📄 Uploaded: {upload_data['filename']} (ID: {doc_id})")
    
    # NEW: Display Knowledge Graph URL
    if upload_data.get("graph_image_url"):
        print(f"🕸️  Knowledge Graph Generated: {SERVER_URL}{upload_data['graph_image_url']}")
    
    print("\n--- Fetching Knowledge Graph Data ---")
    graph_resp = requests.get(f"{BASE_URL}/documents/{doc_id}/graph", headers=headers)
    if graph_resp.status_code == 200:
        graph_data = graph_resp.json()
        node_count = len(graph_data.get("nodes", []))
        rel_count = len(graph_data.get("relationships", []))
        print(f"✅ Graph Data Retrieved: {node_count} Nodes, {rel_count} Relationships")

    # 3. Chatbot Loop
    print("\n--- Chat Session (Type 'exit' to quit) ---")
    print(f"Context locked to document: {doc_id}")
    
    while True:
        try:
            user_query = input("\nYou: ").strip()
            
            if user_query.lower() in ['exit', 'quit', 'stop']:
                print("Ending session.")
                break
            
            if not user_query:
                continue

            # Send query with specific document_id context
            payload = {
                "query": user_query,
                "document_ids": [doc_id] # Critical: Pass the ID to keep context
            }
            
            query_resp = requests.post(f"{BASE_URL}/query", headers=headers, json=payload)
            
            if query_resp.status_code == 200:
                answer = query_resp.json()["answer"]
                print(f"Agent: {answer}")
                
                # Optional: Print citations if available in response
                citations = query_resp.json().get("citations", [])
                if citations:
                    print(f"\n[Sources used: {len(citations)}]")
            else:
                print(f"Error: {query_resp.text}")
                
        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break

if __name__ == "__main__":
    main()