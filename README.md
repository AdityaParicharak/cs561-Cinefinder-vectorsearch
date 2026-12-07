# CineFinder: Building a SQL-First Movie Recommendation Engine with PostgreSQL and pgvector

**Course:** CS 561 — Advanced Database Concepts (Fall 2026)  
**Group 2:** Aditya Paricharak, Evangeline Madhumitha Amala Andrew, Dave Majeed

**Demo Video:** [Watch the CineFinder Demo on YouTube](https://www.youtube.com/watch?v=-WBKSAQjUqo)

---

## 1. What We Built and Why It Matters

Normal movie search only looks for exact matching words. If you type *"psychological thrillers with unexpected plot twists,"* a standard keyword search looks for those literal words inside a movie's title or description. If a great thriller uses different words to describe its story, regular search misses it completely.

**CineFinder** fixes this by searching based on **meaning** instead of exact words. Instead of pulling 10,000 rows and 768-float embeddings into Python to score and sort them in application memory, we built the retrieval engine directly inside **PostgreSQL 16** with **`pgvector`**. Filtering, distance math, index tuning, and top-$K$ ranking all happen inside SQL, keeping the Flask backend lightweight and easy to run locally.

---

## 2. How the System Works

Think of CineFinder like a smart library where every movie is stored with a numerical "fingerprint" of its plot and vibe:

1. **Dockerized Database (`docker-compose.yml`):** PostgreSQL 16 with `pgvector` runs inside a Docker container (`cs561_pgvector` on port `5433`), with our local `./data` folder mounted directly into the container so SQL can ingest data cleanly without moving giant files around manually.
2. **Loading 10,000 Movies (`schema_and_load.sql`):** We used PostgreSQL's `COPY` command to load 10,000 movies (`1888–2024`) from `movies_10000_nomic.csv` into a staging table, cast the 768-dimensional embedding strings into `VECTOR(768)`, and inserted clean rows into our `movies` table (`entertainment_id`, `name`, `type`, `year`, `genre`, `language`, `rating`, `description`, `embedding_text`, `runtime`, `tagline`, `popularity`, `embedding_768d`).
3. **Speeding Up Search (`indexes_and_functions.sql`):**
  - **HNSW Vector Index (`idx_movies_hnsw`):** Organizes all 10,000 movie vectors into a multi-layer proximity graph so PostgreSQL doesn't have to brute-force scan every row on every query.
  - **B-Tree Metadata Indexes:** Indexes on `year`, `rating`, and `language` speed up structured attribute filtering before or alongside vector search.
  - **SQL Stored Functions:** `search_movies_semantic()` executes filtered semantic search and transaction-scoped `hnsw.ef_search` tuning in one SQL call, while `find_similar_movies()` computes "more like this" recommendations purely in SQL with zero Python loops.
4. **Lightweight Web App (`app.py` + `frontend/`):** When a user types a natural-language query or applies filters in the browser, Flask (port `5001`) encodes the query text into a 768-dimensional vector using `nomic-ai/nomic-embed-text-v1.5` and calls PostgreSQL directly to return ranked movie matches.

---

## 3. How the Math and Search Algorithms Work

### 3.1 Measuring Similarity (Cosine Distance)
Every movie and search query is represented as a 768-dimensional vector. PostgreSQL's `<=>` operator computes Cosine Distance between the query vector ($\mathbf{q}$) and a movie vector ($\mathbf{m}$):

$$d_{\cos}(\mathbf{q}, \mathbf{m}) = 1 - \frac{\mathbf{q} \cdot \mathbf{m}}{\|\mathbf{q}\|_2 \|\mathbf{m}\|_2}$$

We convert that distance into a similarity score ($1 - d_{\cos}(\mathbf{q}, \mathbf{m})$):
- **Closer to `1.0`:** Tighter semantic alignment in plot, tone, or theme.
- **Closer to `0.0`:** Weak or unrelated semantic match.

**Step-by-Step Example (Simplified 3-Number Vectors):**  
Suppose a user searches for a dark mystery ($\mathbf{q} = [0.8, 0.6, 0.0]$) and we compare two candidate movies:
- **Movie A (Psychological Thriller):** $\mathbf{m}_A = [0.8, 0.6, 0.0]$
  1. Dot product: $(0.8 \times 0.8) + (0.6 \times 0.6) + (0.0 \times 0.0) = 0.64 + 0.36 + 0 = 1.00$
  2. Vector lengths: $\|\mathbf{q}\|_2 = \sqrt{0.64 + 0.36} = 1.00$, and $\|\mathbf{m}_A\|_2 = 1.00$
  3. Cosine distance: $1 - \frac{1.00}{1.00 \times 1.00} = 0.00 \rightarrow \text{Similarity} = \mathbf{1.00}$ (exact directional match)
- **Movie B (Light Family Comedy):** $\mathbf{m}_B = [0.0, 0.0, 1.0]$
  1. Dot product: $(0.8 \times 0) + (0.6 \times 0) + (0.0 \times 1.0) = 0.00$
  2. Cosine distance: $1 - \frac{0.00}{1.00 \times 1.00} = 1.00 \rightarrow \text{Similarity} = \mathbf{0.00}$ (orthogonal / unrelated)

### 3.2 Comparing the Three Search Methods
- **Exact KNN (Sequential / Brute-Force Scan):** Evaluates `<=>` across all 10,000 rows to get `1.00` ground-truth Recall@10, trading higher scan latency as row count grows.
- **IVFFlat (Cluster Buckets):** Partitions vectors into `100` Voronoi clusters (`lists = 100`) using k-means. At query time, `probes` sets how many clusters to visit—fast at low `probes`, but prone to missing boundary neighbors if `probes` is too small.
- **HNSW (Multi-Layer Shortcut Graph):** Builds a hierarchical graph (`m = 16`, `ef_construction = 64`) where upper layers jump across distant regions and lower layers refine local neighbors. `ef_search` controls candidate queue breadth during search.

---

## 4. Benchmark Results on 10,000 Movies

We ran 10 natural-language queries against our 10,000-row `movies` table (`benchmark_and_filters.py`) and measured **Avg Latency (ms)** alongside **Avg Recall@10** against Exact KNN ground truth.

### 4.1 Speed vs. Accuracy: Exact KNN vs. IVFFlat vs. HNSW

| Index Type | Setting | Avg Latency (ms) | Avg Recall@10 | Speedup vs. Exact KNN |
| :--- | :--- | :---: | :---: | :---: |
| Exact KNN | `exact` | 21.40 | 1.00 | 1.0x (baseline) |
| IVFFlat | `probes=1` | 0.51 | 0.54 | 42.0x |
| IVFFlat | `probes=5` | 0.57 | 0.81 | 37.5x |
| IVFFlat | `probes=10` | 0.68 | 0.87 | 31.5x |
| IVFFlat | `probes=20` | 1.10 | 0.94 | 19.5x |
| HNSW | `ef=10` | 0.59 | 0.90 | 36.3x |
| HNSW | `ef=20` | 0.66 | 0.98 | 32.4x |
| HNSW | `ef=40` | 0.81 | 0.99 | 26.4x |
| HNSW | `ef=100` | 1.20 | 1.00 | 17.8x |

**What This Means:**
- **HNSW dominates IVFFlat on the accuracy-latency curve:** At `ef=20` (`0.66 ms`), HNSW already hits `0.98` Recall@10, beating IVFFlat's highest tested setting (`probes=20` at `0.94` Recall@10 and `1.10 ms`).
- **Sweet spot vs. near-exact:** HNSW at `ef=40` delivers **`0.81 ms`** (**26.4x faster** than Exact KNN's `21.40 ms`) with **`0.99` Recall@10**, while `ef=100` hits **`1.00` Recall@10** in **`1.20 ms`**.

### 4.2 Combining Filters (Year, Genre, Rating) with Vector Search

| Filter Scenario | Method | Avg Returned (of 10) | Avg Latency (ms) | Avg Recall@10 |
| :--- | :--- | :---: | :---: | :---: |
| Broad Filter (`year >= 2000`) | Exact KNN | 10.0 | 13.44 | 1.00 |
| Broad Filter (`year >= 2000`) | HNSW (`ef=40`) | 10.0 | 0.91 | 0.97 |
| Broad Filter (`year >= 2000`) | HNSW (`ef=200`) | 10.0 | 11.80 | 1.00 |
| Strict Filter (`Comedy, year >= 2000, rating >= 7.0`) | Exact KNN | 10.0 | 4.03 | 1.00 |
| Strict Filter (`Comedy, year >= 2000, rating >= 7.0`) | HNSW (`ef=40`) | 10.0 | 1.70 | 1.00 |
| Strict Filter (`Comedy, year >= 2000, rating >= 7.0`) | HNSW (`ef=200`) | 10.0 | 1.64 | 1.00 |

**What This Means:**
- **Broad filters still benefit heavily from HNSW:** Filtering only on `year >= 2000` leaves a large candidate pool, so HNSW (`ef=40`) drops average latency from `13.44 ms` to **`0.91 ms`** (**14.8x faster**) while maintaining `0.97` Recall@10.
- **Strict filters narrow the candidate space early:** Adding `Comedy`, `year >= 2000`, and `rating >= 7.0` leverages B-tree selectivity (`idx_movies_rating`) to trim candidates down to ~198 rows, keeping latency between **`1.64 ms` and `4.03 ms`** at `1.00` Recall@10.

### 4.3 Pure SQL Recommendations & Disk Footprint
- **SQL-Only "More Like This" Test:** Calling `SELECT * FROM find_similar_movies('Road Trip', 5);` returned *College Road Trip* (`0.7548`), *Fast Lane to Malibu* (`0.7532`), *Sex Drive* (`0.7312`), *The Hitcher* (`0.6941`), and *100 Mile Rule* (`0.6921`) directly inside PostgreSQL with no Python post-processing.
- **Storage Cost (`v_storage_footprint`):**
  - Raw `movies` table: **47 MB**
  - HNSW index (`idx_movies_hnsw`): **39 MB**
  - All indexes combined (HNSW + B-trees): **40 MB**
  - Total disk space: **87 MB** (~1.85x base table size for ~26x faster typical vector search).

---

## 5. Concurrency & Transaction Isolation

Our Vector search movie design assumes `READ COMMITTED` transaction isolation level which is the default level in PostgreSQL. Our system is read-only as users would type a description of the movie, select the filters such as language, year, viewer’s age and genre. The system then retrieves relevant movies using similarity search and generates the recommendations using the RAG pipeline.

Since the users do not modify the records we feel there is no need for stronger transaction isolation. `READ COMMITTED` is sufficient as it ensures that queries only access the committed data while multiple searches happen concurrently. In addition, `search_movies_semantic()` sets `hnsw.ef_search` locally inside the active transaction (`set_config(..., true)`), so concurrent users do not overwrite each other's search settings.

With the use of `READ COMMITTED`, dirty reads are prevented and it theoretically allows non-repeatable reads and phantom reads, but our system’s design eliminates those issues in practice. Our system uses a static movie dataset with 10,000 movies and with precomputed search and retrieve operations. Since users cannot insert or delete movie records, non-repeatable reads and phantom reads are not expected during normal operation. Lost update and write skew are also not applicable.

During testing we searched for *‘Recommend psychological thrillers with unexpected plot twists’*, then performed another search and repeated the original search. The original recommendations remained consistent.

Our system design avoids these 5 concurrency anomalies by maintaining a read-only search with a static database of 10,000 movies. PostgreSQL’s MVCC allows multiple users to retrieve committed data concurrently without blocking each other. We accept the limitations of `READ COMMITTED` as they do not affect our read-only workload.

---

## 6. Conclusion & Future Improvements

CineFinder demonstrates that PostgreSQL 16 with `pgvector` can run low-latency semantic movie retrieval, metadata filtering, and graph-based similarity queries directly inside the database. With HNSW at `ef=40`, queries over 10,000 movies run in **`0.81 ms`** at **`0.99` Recall@10** without sacrificing relational SQL ergonomics or concurrent read stability.

**Next Steps:**
1. **Conversational RAG Explanations:** Pass retrieved rows and plot summaries (`rag_chat.py`) into an LLM prompt with strict grounding so explanations stay tied to database results.
2. **Hybrid Lexical + Vector Retrieval:** Combine PostgreSQL full-text search (`tsvector` / `ts_rank`) with `pgvector` cosine distance via Reciprocal Rank Fusion (RRF) for exact names and keywords alongside semantic vibe queries.
3. **Larger Scale & Vector Compression:** Benchmark beyond 100,000 movies and evaluate `halfvec` / quantization trade-offs to keep memory footprint lean.

---

## 7. Contributions

- **Aditya Paricharak:** Set up the Dockerized PostgreSQL 16 + `pgvector` environment (`docker-compose.yml`), wrote bulk ingestion (`schema_and_load.sql`), HNSW/IVFFlat/B-tree indexing and SQL stored functions (`indexes_and_functions.sql`), and 10,000-row benchmark scripts (`benchmark_and_filters.py`), wired the Flask backend on port `5001` to the frontend API, and handled `README.md` documentation and GitHub repository workflow.
- **Evangeline Madhumitha Amala Andrew:** Built the frontend UI (`frontend/index.html`, `script.js`, `style.css`), contributed to database schema design, and helped write and refine project documentation.
- **Dave Majeed:** Proposed sourcing an additional dataset for extra relational tables (actors and languages), which remains a solid extension idea for expanding relational schema complexity in future work.