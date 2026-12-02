-- 1. Build HNSW Vector Index (Cosine Distance)
DROP INDEX IF EXISTS idx_movies_ivfflat CASCADE;
DROP INDEX IF EXISTS idx_movies_hnsw CASCADE;

CREATE INDEX idx_movies_hnsw
ON movies USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 2. Build B-Tree Indexes for Fast Metadata Pre-Filtering
CREATE INDEX IF NOT EXISTS idx_movies_year ON movies (year);
CREATE INDEX IF NOT EXISTS idx_movies_rating ON movies (rating);
CREATE INDEX IF NOT EXISTS idx_movies_language ON movies (language);

-- 3. Stored Function: Semantic Search + Optional SQL Metadata Filters
CREATE OR REPLACE FUNCTION search_movies_semantic(
    p_query_vector VECTOR(768),
    p_year INTEGER DEFAULT NULL,
    p_language TEXT DEFAULT NULL,
    p_genre TEXT DEFAULT NULL,
    p_min_rating REAL DEFAULT NULL,
    p_limit INTEGER DEFAULT 10,
    p_ef_search INTEGER DEFAULT 40
)
RETURNS TABLE (
    entertainment_id INTEGER,
    name TEXT,
    year INTEGER,
    genre TEXT,
    language TEXT,
    rating REAL,
    description TEXT,
    cosine_similarity DOUBLE PRECISION
)
LANGUAGE plpgsql
AS $$
BEGIN
    -- Scoped strictly to this transaction (safe for concurrent users)
    PERFORM set_config('hnsw.ef_search', p_ef_search::TEXT, true);

    RETURN QUERY
    SELECT
        m.entertainment_id,
        m.name,
        m.year,
        m.genre,
        m.language,
        m.rating,
        m.description,
        (1 - (m.embedding <=> p_query_vector))::DOUBLE PRECISION AS cosine_similarity
    FROM movies m
    WHERE (p_year IS NULL OR m.year = p_year)
      AND (p_language IS NULL OR m.language = p_language)
      AND (p_genre IS NULL OR m.genre ILIKE '%' || p_genre || '%')
      AND (p_min_rating IS NULL OR m.rating >= p_min_rating)
    ORDER BY m.embedding <=> p_query_vector
    LIMIT p_limit;
END;
$$;

-- 4. Pure SQL "More Like This" Function (ZERO Python Needed)
CREATE OR REPLACE FUNCTION find_similar_movies(
    p_movie_title TEXT,
    p_limit INTEGER DEFAULT 5
)
RETURNS TABLE (
    name TEXT,
    year INTEGER,
    genre TEXT,
    rating REAL,
    cosine_similarity NUMERIC
)
LANGUAGE sql
AS $$
    WITH target AS (
        SELECT embedding, name AS target_name
        FROM movies
        WHERE movies.name ILIKE p_movie_title
        LIMIT 1
    )
    SELECT
        m.name,
        m.year,
        m.genre,
        m.rating,
        ROUND((1 - (m.embedding <=> t.embedding))::numeric, 4) AS cosine_similarity
    FROM movies m, target t
    WHERE m.name <> t.target_name
    ORDER BY m.embedding <=> t.embedding
    LIMIT p_limit;
$$;

-- 5. Analytical View: Table vs. Index Storage Footprint
CREATE OR REPLACE VIEW v_storage_footprint AS
SELECT
    pg_size_pretty(pg_table_size('movies')) AS raw_table_size,
    pg_size_pretty(pg_relation_size('idx_movies_hnsw')) AS hnsw_index_size,
    pg_size_pretty(pg_indexes_size('movies')) AS all_indexes_size,
    pg_size_pretty(pg_total_relation_size('movies')) AS total_disk_size;