QUERY_SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    query_text TEXT NOT NULL CHECK (length(query_text) >= 3),
    query_embedding_id VARCHAR(255), -- Pinecone query ID
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    response_time_ms INTEGER,
    confidence_score FLOAT CHECK (confidence_score BETWEEN 0 AND 1)
);
"""

QUERY_INDEXES = [
    """CREATE INDEX IF NOT EXISTS idx_queries_user_created ON queries(user_id, created_at DESC);"""
]

QUERY_RESULT_SCHEMA = """
CREATE TABLE IF NOT EXISTS query_results (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    query_id UUID REFERENCES queries(id) ON DELETE CASCADE,
    document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id UUID REFERENCES chunks(id) ON DELETE CASCADE,
    relevance_score FLOAT NOT NULL CHECK (relevance_score BETWEEN 0 AND 1),
    rank_position INTEGER NOT NULL CHECK (rank_position >= 1),
    answer_text TEXT,
    citations JSONB DEFAULT '[]',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

QUERY_RESULT_INDEXES = [
    """CREATE INDEX IF NOT EXISTS idx_query_results_lookup ON query_results(query_id, rank_position);""",
    """CREATE INDEX IF NOT EXISTS idx_query_results_document ON query_results(document_id);""",
    """CREATE INDEX IF NOT EXISTS idx_query_results_score ON query_results(relevance_score DESC);""",
    """CREATE INDEX IF NOT EXISTS idx_query_results_citations ON query_results USING GIN (citations);"""
]