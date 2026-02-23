DOCUMENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    title VARCHAR(500) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    file_type VARCHAR(50) NOT NULL CHECK (file_type IN ('pdf', 'docx', 'txt')),
    file_size INTEGER NOT NULL CHECK (file_size > 0 AND file_size < 52428800),
    storage_path VARCHAR(1000) NOT NULL,
    status VARCHAR(50) NOT NULL CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
    total_pages INTEGER,
    total_chunks INTEGER,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    processed_at TIMESTAMP,
    metadata JSONB DEFAULT '{}'
);
"""

DOCUMENT_INDEXES = [
    """CREATE INDEX IF NOT EXISTS idx_documents_user_uploaded ON documents(user_id, uploaded_at DESC);""",
    """CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);""",
    """CREATE INDEX IF NOT EXISTS idx_documents_metadata ON documents USING GIN (metadata);"""
]