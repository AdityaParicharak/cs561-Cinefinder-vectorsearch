-- 1. Pure SQL "More Like This" Demo (No Python!)
SELECT * FROM find_similar_movies('Road Trip', 5);

-- 2. Exact KNN Query Plan (Force Sequential Scan)
BEGIN;
SET LOCAL enable_indexscan = off;
SET LOCAL enable_bitmapscan = off;
EXPLAIN ANALYZE
SELECT name, year, rating
FROM movies
ORDER BY embedding <=> (SELECT embedding FROM movies WHERE name = 'Road Trip' LIMIT 1)
LIMIT 10;
COMMIT;

-- 3. HNSW Index Query Plan (Force Index Scan, ef_search = 40)
BEGIN;
SET LOCAL enable_seqscan = off;
SET LOCAL hnsw.ef_search = 40;
EXPLAIN ANALYZE
SELECT name, year, rating
FROM movies
ORDER BY embedding <=> (SELECT embedding FROM movies WHERE name = 'Road Trip' LIMIT 1)
LIMIT 10;
COMMIT;

-- 4. Metadata Filtering Query Plan (Proves B-Tree Pre-Filtering)
EXPLAIN ANALYZE
SELECT name, year, genre, rating
FROM movies
WHERE genre ILIKE '%Comedy%'
  AND year >= 2000
  AND rating >= 7.0
ORDER BY embedding <=> (SELECT embedding FROM movies WHERE name = 'Road Trip' LIMIT 1)
LIMIT 10;

-- 5. Storage & Index Size Audit
SELECT * FROM v_storage_footprint;

-- 6. Verify Default Concurrency Isolation Level (CS 561 Requirement)
SHOW transaction_isolation;