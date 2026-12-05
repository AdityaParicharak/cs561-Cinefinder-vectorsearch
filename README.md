# CineFinder: A SQL-First Semantic Movie Recommendation Engine Using PostgreSQL and pgvector

**Course:** CS 561 — Advanced Database Concepts (Fall 2026)  
**Group 2:** Aditya Paricharak, Evangeline Madhumitha Amala Andrew, Dave Majeed.

---

## 1. Executive Overview & Problem Statement
Traditional keyword-based movie search relies on exact lexical overlap between a user's search terms and a film's title, genre tags, or plot summary. When users search by abstract mood, narrative structure, or thematic similarity (e.g., *"psychological thrillers with unexpected plot twists"*), lexical queries fail to surface relevant titles that do not share the exact query vocabulary.

**CineFinder** addresses this limitation using a SQL-first vector search architecture built on **PostgreSQL 16** and the **`pgvector`** extension. Rather than offloading similarity ranking, index traversal, and metadata filtering to external application-layer code, CineFinder executes vector distance calculations, Approximate Nearest Neighbor (ANN) index scans, and relational pre-filtering natively inside PostgreSQL stored functions.

---

## 2. System Architecture & Data Pipeline

### 2.1 Technology Stack & Containerized Deployment
* **Database Engine:** PostgreSQL 16 with `pgvector` running inside a Docker container (`cs561_pgvector`, exposed on port `5433`) with persistent volume storage (`pgvector_data`) and a mounted `./data:/data` ingestion directory.
* **Embedding Model:** `nomic-ai/nomic-embed-text-v1.5`, producing 768-dimensional dense semantic vectors.
* **Backend & Frontend:** Lightweight Python 3.11 / Flask service (`app.py`, port `5001`) paired with a static HTML/CSS/JavaScript interface (`frontend/`). Python's runtime responsibility is intentionally minimal: it encodes incoming natural-language queries into 768-dimensional vectors and delegates all filtering, ranking, and Top-$K$ selection to PostgreSQL.

### 2.2 Ingestion & Relational Schema (`schema_and_load.sql`)
1. **Staging & Bulk Ingestion:** Raw movie records from `movies_10000_nomic.csv` (10,000 movies spanning release years `1888` to `2024`) are loaded into a temporary staging table (`movies_staging`) via PostgreSQL's native `COPY` command.
2. **Type Casting & Production Load:** Records are validated, cast (`year::INTEGER`, `embedding_768d::VECTOR(768)`), and inserted into the production `movies` table with `entertainment_id` as the `PRIMARY KEY` and `NOT NULL` constraints on `name` and `embedding`.

### 2.3 Indexes & SQL Stored Functions (`indexes_and_functions.sql`)
* **Vector Index:** Hierarchical Navigable Small World (HNSW) index (`idx_movies_hnsw`) using cosine distance (`vector_cosine_ops`) with build parameters `m = 16` and `ef_construction = 64`.
* **Relational Metadata Indexes:** B-tree indexes on `year` (`idx_movies_year`), `rating` (`idx_movies_rating`), and `language` (`idx_movies_language`) to accelerate relational filtering predicates.
* **Stored Search Functions:**
  * `search_movies_semantic(p_query_vector, p_year, p_language, p_genre, p_min_rating, p_limit, p_ef_search)`: Applies transaction-scoped `hnsw.ef_search` via `set_config(..., true)`, evaluates optional metadata filters (`year`, `language`, `genre`, `rating`), and ranks candidates by cosine distance (`<=>`), returning cosine similarity $1 - (\mathbf{u} \Leftrightarrow \mathbf{v})$.
  * `find_similar_movies(p_movie_title, p_limit)`: Pure SQL item-to-item recommendation function requiring zero Python execution.

---

## 3. Mathematical Formulation & Algorithm Overview

### 3.1 Cosine Distance & Similarity
Given a 768-dimensional query embedding $\mathbf{q} \in \mathbb{R}^{768}$ and a movie embedding $\mathbf{m} \in \mathbb{R}^{768}$, `pgvector`'s `<=>` operator computes cosine distance:

$$d_{\cos}(\mathbf{q}, \mathbf{m}) = 1 - \frac{\mathbf{q} \cdot \mathbf{m}}{\|\mathbf{q}\|_2 \|\mathbf{m}\|_2}$$

CineFinder converts this distance into a bounded similarity score $s(\mathbf{q}, \mathbf{m}) = 1 - d_{\cos}(\mathbf{q}, \mathbf{m}) \in [-1, 1]$, where values closer to $1.0$ indicate stronger semantic alignment.

### 3.2 Indexing Algorithms Compared
* **Exact KNN (Sequential Scan):** Computes exact cosine distances across all $N = 10,000$ rows and performs a Top-$K$ heapsort ($O(N \cdot d)$ complexity), guaranteeing $\text{Recall@10} = 1.00$ at the cost of linear scan latency.
* **IVFFlat (Inverted File with Flat Compression):** Partitions vectors into `lists = 100` Voronoi cells via k-means clustering. At query time, `probes` controls how many nearest clusters are searched, trading recall for speed.
* **HNSW (Hierarchical Navigable Small World):** Constructs a multi-layer proximity graph where upper layers provide long-range skips and the base layer enables fine-grained greedy traversal. `m = 16` caps bi-directional links per node, `ef_construction = 64` governs build-time candidate list size, and `ef_search` tunes query-time beam width.

---

## 4. Experimental Evaluation & Benchmarks

All experiments were executed against the 10,000-movie dataset in PostgreSQL 16 (`pgvector`), evaluated across 10 benchmark natural-language queries using `Recall@10` relative to Exact KNN ground truth.

### 4.1 Index Parameter Sweep: Exact KNN vs. IVFFlat vs. HNSW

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

**Key Observations:**
* **Dominance of HNSW over IVFFlat:** Across every operating point, HNSW achieves superior recall at comparable or lower latency. At `ef=20` (`0.66 ms`), HNSW already achieves `0.98` Recall@10—outperforming IVFFlat's highest tested setting (`probes=20`, `0.94` Recall@10 at `1.10 ms`).
* **Optimal Production Operating Point:** HNSW with `ef_search = 40` delivers `0.99` Recall@10 in `0.81 ms` (**26.4x faster** than Exact KNN's `21.40 ms`), while `ef_search = 100` matches exact ground truth (`1.00` Recall@10) in `1.20 ms` (**17.8x speedup**).

### 4.2 Hybrid Metadata Filtering + Vector Search

| Filter Scenario | Method | Avg Returned (of 10) | Avg Latency (ms) | Avg Recall@10 |
| :--- | :--- | :---: | :---: | :---: |
| Broad Filter (`year >= 2000`) | Exact KNN | 10.0 | 13.44 | 1.00 |
| Broad Filter (`year >= 2000`) | HNSW (`ef=40`) | 10.0 | 0.91 | 0.97 |
| Broad Filter (`year >= 2000`) | HNSW (`ef=200`) | 10.0 | 11.80 | 1.00 |
| Strict Filter (`Comedy, year >= 2000, rating >= 7.0`) | Exact KNN | 10.0 | 4.03 | 1.00 |
| Strict Filter (`Comedy, year >= 2000, rating >= 7.0`) | HNSW (`ef=40`) | 10.0 | 1.70 | 1.00 |
| Strict Filter (`Comedy, year >= 2000, rating >= 7.0`) | HNSW (`ef=200`) | 10.0 | 1.64 | 1.00 |

**Key Observations:**
* **Broad Selectivity:** When a large fraction of the table satisfies the filter (`year >= 2000`), HNSW (`ef=40`) reduces query latency from `13.44 ms` to `0.91 ms` (**14.8x faster**) while maintaining `0.97` Recall@10.
* **High Selectivity & Planner Adaptation:** Under strict multi-attribute filters (`Comedy`, `year >= 2000`, `rating >= 7.0`), PostgreSQL's query planner leverages the `idx_movies_rating` B-tree bitmap index scan to narrow 10,000 rows down to 198 matching candidates before distance sorting, keeping latency between `1.64 ms` and `4.03 ms` with `1.00` Recall@10 across all methods.

### 4.3 Pure SQL Item-to-Item Quality & Storage Footprint
* **Pure SQL Qualitative Validation (`find_similar_movies('Road Trip', 5)`):** Returned *College Road Trip* (`0.7548`), *Fast Lane to Malibu* (`0.7532`), *Sex Drive* (`0.7312`), *The Hitcher* (`0.6941`), and *100 Mile Rule* (`0.6921`) directly from SQL without invoking Python.
* **Storage Overhead (`v_storage_footprint`):**
  * Raw `movies` table size: **47 MB**
  * HNSW vector index (`idx_movies_hnsw`): **39 MB**
  * All indexes combined (HNSW + B-tree indexes): **40 MB**
  * Total relation disk footprint: **87 MB** (roughly 1.85x raw table size to enable sub-millisecond ANN retrieval).

---

## 5. Concurrency Control & Transaction Isolation

Our vector search movie design assumes the `READ COMMITTED` transaction isolation level, which is the default level in PostgreSQL. Our system is read-only, as users type a description of the movie and select filters such as language, year, viewer's age, and genre. The system then retrieves relevant movies using similarity search and generates the recommendations using the RAG pipeline.

Since users do not modify the records, there is no need for stronger transaction isolation. `READ COMMITTED` is sufficient because it ensures that queries only access committed data while multiple searches happen concurrently. Additionally, `search_movies_semantic()` scopes `hnsw.ef_search` strictly to the active transaction (`set_config('hnsw.ef_search', p_ef_search::TEXT, true)`), preventing concurrent sessions from overwriting each other's search parameters.

With the use of `READ COMMITTED`, dirty reads are prevented; while `READ COMMITTED` theoretically allows non-repeatable reads and phantom reads, our system's design eliminates them in practice. Our system uses a static movie dataset of 10,000 movies with precomputed embeddings and read-only search and retrieval operations. Because users cannot insert, update, or delete movie records, non-repeatable reads and phantom reads do not occur during normal operation, and lost updates and write skew are likewise not applicable.

During testing, we searched for *"Recommend psychological thrillers with unexpected plot twists"*, performed another search, and then repeated the original search; the original recommendations remained consistent.

Overall, our system design avoids all five concurrency anomalies (dirty reads, non-repeatable reads, phantom reads, lost updates, and write skew) by pairing a read-only search workload with a static 10,000-movie database. PostgreSQL's Multi-Version Concurrency Control (MVCC) allows multiple users to retrieve committed data concurrently without read locks, so accepting the theoretical trade-offs of `READ COMMITTED` introduces no consistency risk to our workload.

---

## 6. Conclusion & Future Extensions
CineFinder demonstrates that PostgreSQL with `pgvector` can serve as a complete, self-contained semantic retrieval engine. By keeping HNSW graph search, cosine similarity scoring, and B-tree metadata filtering inside SQL stored functions, the system achieves **0.81 ms** search latency at **0.99 Recall@10** on 10,000 movies while preserving standard relational ACID guarantees and MVCC concurrency.

**Planned & Potential Extensions:**
1. **Conversational RAG Grounding:** Passing Top-$K$ retrieved movie plots and metadata into a constrained LLM prompt to generate grounded explanations without hallucinated titles.
2. **Hybrid Lexical + Dense Search (RRF):** Combining PostgreSQL `tsvector` full-text search with `pgvector` cosine rankings via Reciprocal Rank Fusion to handle exact actor/director names alongside conceptual queries.
3. **Scale-Out Benchmarking:** Expanding ingestion from 10,000 rows to the full 1M+ movie corpus and evaluating `halfvec` / scalar quantization to reduce the HNSW memory footprint.