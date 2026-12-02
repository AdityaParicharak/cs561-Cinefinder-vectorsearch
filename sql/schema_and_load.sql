-- 1. Enable the pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Reset tables for a clean, reproducible load
DROP TABLE IF EXISTS movies CASCADE;
DROP TABLE IF EXISTS movies_staging;

-- 3. Staging table matching all 13 columns in movies_10000_nomic.csv
CREATE TEMP TABLE movies_staging (
    entertainment_id INTEGER,
    name TEXT,
    type TEXT,
    year REAL,
    genre TEXT,
    language TEXT,
    rating REAL,
    description TEXT,
    embedding_text TEXT,
    runtime REAL,
    tagline TEXT,
    popularity REAL,
    embedding_768d TEXT
);

-- 4. Native PostgreSQL bulk load directly from the mounted /data folder
COPY movies_staging
FROM '/data/movies_10000_nomic.csv'
WITH (FORMAT csv, HEADER true, NULL '');

-- 5. Create the clean production table
CREATE TABLE movies (
    entertainment_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT,
    year INTEGER,
    genre TEXT,
    language TEXT,
    rating REAL,
    description TEXT,
    embedding_text TEXT,
    runtime REAL,
    tagline TEXT,
    popularity REAL,
    embedding VECTOR(768) NOT NULL
);

-- 6. Clean, cast, and transfer all 10,000 rows into production
INSERT INTO movies (
    entertainment_id, name, type, year, genre, language, rating,
    description, embedding_text, runtime, tagline, popularity, embedding
)
SELECT
    entertainment_id,
    name,
    type,
    year::INTEGER,
    genre,
    language,
    rating,
    description,
    embedding_text,
    runtime,
    tagline,
    popularity,
    embedding_768d::VECTOR(768)
FROM movies_staging
ON CONFLICT (entertainment_id) DO NOTHING;

-- 7. Verify row count and vector dimensions
SELECT
    COUNT(*) AS total_movies,
    MIN(year) AS earliest_year,
    MAX(year) AS latest_year,
    vector_dims(embedding) AS embedding_dims
FROM movies
GROUP BY vector_dims(embedding);