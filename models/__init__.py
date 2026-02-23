import psycopg

from config import get_pg_connection
from .user import USER_SCHEMA, USER_INDEXES
from .document import DOCUMENT_SCHEMA, DOCUMENT_INDEXES
from .chunk import CHUNK_SCHEMA, CHUNK_INDEXES
from .query import (
    QUERY_SCHEMA, QUERY_INDEXES, 
    QUERY_RESULT_SCHEMA, QUERY_RESULT_INDEXES
)

def create_tables():
    """
    Creates all required tables (users, documents, chunks, queries, query_results) 
    with strict constraints and indexes.
    """
    # 1. Extensions
    commands = ["""CREATE EXTENSION IF NOT EXISTS "uuid-ossp";"""]
    
    # 2. Tables (Order matters due to Foreign Keys)
    commands.append(USER_SCHEMA)
    commands.extend(USER_INDEXES)
    
    commands.append(DOCUMENT_SCHEMA)
    commands.extend(DOCUMENT_INDEXES)
    
    commands.append(CHUNK_SCHEMA)
    commands.extend(CHUNK_INDEXES)
    
    commands.append(QUERY_SCHEMA)
    commands.extend(QUERY_INDEXES)
    
    commands.append(QUERY_RESULT_SCHEMA)
    commands.extend(QUERY_RESULT_INDEXES)

    conn = None
    try:
        conn = get_pg_connection()
        cur = conn.cursor()
        print("🔄 Connecting to PostgreSQL...")

        for command in commands:
            cur.execute(command)
        
        conn.commit()
        cur.close()
        print("✅ All tables (users, documents, chunks, queries, query_results) created successfully.")

    except (Exception, psycopg.DatabaseError) as error:
        print(f"❌ Error creating tables: {error}")
    finally:
        if conn is not None:
            conn.close()
            print("🔌 Database connection closed.")

# Allow running this module directly to initialize DB
if __name__ == '__main__':
    create_tables()