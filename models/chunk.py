CHUNK_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL CHECK (length(content) <= 4000),
    vector_id VARCHAR(255) NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    page_number INTEGER CHECK (page_number > 0),
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL CHECK (start_char < end_char),
    metadata JSONB DEFAULT '{}'
);
"""

CHUNK_INDEXES = [
    """CREATE INDEX IF NOT EXISTS idx_chunks_document_index ON chunks(document_id, chunk_index);""",
    """CREATE INDEX IF NOT EXISTS idx_chunks_vector_id ON chunks(vector_id);""",
    """CREATE INDEX IF NOT EXISTS idx_chunks_page_number ON chunks(page_number);"""
]