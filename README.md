# CineFinder: Building a SQL-First Movie Recommendation Engine with PostgreSQL and pgvector

**Course:** CS 561 — Advanced Database Concepts (Fall 2026)  
**Group 2:** Aditya Paricharak, Evangeline Madhumitha Amala Andrew, Dave Majeed

**Demo Video:** [Watch the CineFinder Demo on YouTube](https://www.youtube.com/watch?v=-WBKSAQjUqo)

---

## 1. What We Built and Why It Matters

Normal movie search only looks for exact matching words. If you type *"psychological thrillers with unexpected plot twists,"* a standard keyword search looks for those literal words inside a movie's title or description. If a great thriller uses different words to describe its story, regular search misses it completely.

**CineFinder** fixes this by searching based on **meaning** instead of exact words. We built the whole search engine directly inside **PostgreSQL 16** using the **`pgvector`** extension. Instead of pulling thousands of movies into Python and sorting them there, our SQL database handles the math, indexing, and filtering itself.

---

## 2. How the System Works

Think of CineFinder like a smart library where every movie is stored with a numerical "fingerprint" of its plot and vibe:

1. **Dockerized Database (`docker-compose.yml`):** PostgreSQL 16 with `pgvector` runs inside a Docker container (`cs561_pgvector` on port `5433`), with our local `./data` folder mounted directly into the container so SQL can read our dataset cleanly.
2. **Loading 10,000 Movies (`schema_and_load.sql`):** We used PostgreSQL's native `COPY` command to load 10,000 movies (`1888–2024`) from `movies_10000_nomic.csv` into a staging table, converted each movie's text embedding into a 768-number vector (`VECTOR(768)`), and inserted the clean rows into our `movies` table.
3. **Speeding Up Search (`indexes_and_functions.sql`):**
   * **HNSW Vector Index (`idx_movies_hnsw`):** Organizes all 10,000 movie vectors into a fast shortcut map so PostgreSQL does not have to check every single movie one by one.
   * **B-Tree Metadata Indexes:** Standard database indexes on `year`, `rating`, and `language` so filters run fast.
   * **SQL Stored Functions:** `search_movies_semantic()` handles filtering and similarity ranking in one SQL call, and `find_similar_movies()` finds similar titles using pure SQL with zero Python.
4. **Lightweight Web App (`app.py` + `frontend/`):** When a user types a movie description in the browser, Flask (port `5001`) turns that text into a 768-number vector using `nomic-ai/nomic-embed-text-v1.5` and hands it straight to PostgreSQL to fetch the top matches.

---

## 3. How the Math and Search Algorithms Work

### 3.1 Measuring Similarity (Cosine Distance)
Every movie and search query is represented as a list of 768 numbers (a vector). PostgreSQL's `<=>` operator measures the angle between the user's query vector ($\mathbf{q}$) and each movie vector ($\mathbf{m}$):

$$d_{\cos}(\mathbf{q}, \mathbf{m}) = 1 - \frac{\mathbf{q} \cdot \mathbf{m}}{\|\mathbf{q}\|_2 \|\mathbf{m}\|_2}$$

We convert that distance into a simple similarity score ($1 - \text{distance}$):
* **Closer to `1.0`:** Very similar meaning and vibe.
* **Closer to `0.0`:** Unrelated story.

**Step-by-Step Example (Simplified 3-Number Vectors):**  
Suppose a user searches for a dark mystery ($\mathbf{q} = [0.8, 0.6, 0.0]$) and we compare two movies:
* **Movie A (Psychological Thriller):** $\mathbf{m}_A = [0.8, 0.6, 0.0]$
  1. Dot product: $(0.8 \times 0.8) + (0.6 \times 0.6) + (0.0 \times 0.0) = 0.64 + 0.36 + 0 = 1.00$
  2. Vector lengths: $\|\mathbf{q}\|_2 = \sqrt{0.64 + 0.36} = 1.00$, and $\|\mathbf{m}_A\|_2 = 1.00$
  3. Cosine distance: $1 - \frac{1.00}{1.00 \times 1.00} = 0.00 \rightarrow \text{Similarity} = \mathbf{1.00}$ (exact match)
* **Movie B (Light Family Comedy):** $\mathbf{m}_B = [0.0, 0.0, 1.0]$
  1. Dot product: $(0.8 \times 0) + (0.6 \times 0) + (0.0 \times 1.0) = 0.00$
  2. Cosine distance: $1 - \frac{0.00}{1.00 \times 1.00} = 1.00 \rightarrow \text{Similarity} = \mathbf{0.00}$ (no match)

### 3.2 Comparing the Three Search Methods
* **Exact KNN (Brute-Force Scan):** Checks all 10,000 movies one by one. It gives `1.00` (perfect) accuracy, but gets slower as the table grows.
* **IVFFlat (Cluster Buckets):** Groups movies into `100` clusters (`lists = 100`). At search time, `probes` controls how many buckets PostgreSQL opens. Checking fewer buckets is fast, but can miss good matches sitting in neighboring buckets.
* **HNSW (Multi-Layer Shortcut Graph):** Builds a layered network of links (`m = 16`, `ef_construction = 64`). Upper layers take big jumps across the dataset, and lower layers zoom in on the closest neighbors. `ef_search` controls how carefully it explores before picking the top 10.

---

## 4. Benchmark Results on 10,000 Movies

We tested 10 natural-language queries against our 10,000-movie table and compared speed (**Avg Latency**) against accuracy (**Avg Recall@10**, which measures how many of the true top 10 movies were found).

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
* **HNSW clearly beats IVFFlat:** At `ef=20` (`0.66 ms`), HNSW already finds `0.98` of the exact top 10 movies—beating IVFFlat's best setting (`probes=20`, `0.94` recall at `1.10 ms`).
* **Best everyday setting:** HNSW at `ef=40` takes **`0.81 ms`** (**26.4x faster** than Exact KNN's `21.40 ms`) while keeping **`0.99` Recall@10**. Pushing `ef=100` reaches **`1.00` Recall@10** in **`1.20 ms`**.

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
* **Broad filters still need HNSW:** When filtering only by `year >= 2000`, thousands of movies still qualify, so HNSW (`ef=40`) cuts search time from `13.44 ms` down to **`0.91 ms`** (**14.8x faster**) with `0.97` Recall@10.
* **Strict filters shrink the work automatically:** When combining three filters (`Comedy`, `year >= 2000`, `rating >= 7.0`), PostgreSQL uses our B-tree index (`idx_movies_rating`) to narrow 10,000 movies down to just 198 candidates before sorting, keeping latency between **`1.64 ms` and `4.03 ms`** with `1.00` Recall@10.

### 4.3 Pure SQL Recommendations & Disk Footprint
* **SQL-Only "More Like This" Test:** Calling `SELECT * FROM find_similar_movies('Road Trip', 5);` returned *College Road Trip* (`0.7548`), *Fast Lane to Malibu* (`0.7532`), *Sex Drive* (`0.7312`), *The Hitcher* (`0.6941`), and *100 Mile Rule* (`0.6921`) directly from SQL with zero Python code.
* **Storage Cost (`v_storage_footprint`):**
  * Raw `movies` table: **47 MB**
  * HNSW index (`idx_movies_hnsw`): **39 MB**
  * All indexes combined (HNSW + B-trees): **40 MB**
  * Total disk space: **87 MB** (roughly 1.85x the table size to make searches ~26x faster).

---

## 5. Concurrency & Transaction Isolation

Our Vector search movie design assumes `READ COMMITTED` transaction isolation level which is the default level in PostgreSQL. Our system is read-only as users would type a description of the movie, select the filters such as language, year, viewer’s age and genre. The system then retrieves relevant movies using similarity search and generates the recommendations using the RAG pipeline.

Since the users do not modify the records we feel there is no need for stronger transaction isolation. `READ COMMITTED` is sufficient as it ensures that queries only access the committed data while multiple searches happen concurrently. In addition, `search_movies_semantic()` sets `hnsw.ef_search` locally inside the active transaction (`set_config(..., true)`), so concurrent users do not overwrite each other's search settings.

With the use of `READ COMMITTED`, dirty reads are prevented and it theoretically allows non-repeatable reads and phantom reads, but our system’s design eliminates those issues in practice. Our system uses a static movie dataset with 10,000 movies and with precomputed search and retrieve operations. Since users cannot insert or delete movie records, non-repeatable reads and phantom reads are not expected during normal operation. Lost update and write skew are also not applicable.

During testing we searched for *‘Recommend psychological thrillers with unexpected plot twists’*, then performed another search and repeated the original search. The original recommendations remained consistent.

Our system design avoids these 5 concurrency anomalies by maintaining a read-only search with a static database of 10,000 movies. PostgreSQL’s MVCC allows multiple users to retrieve committed data concurrently without blocking each other. We accept the limitations of `READ COMMITTED` as they do not affect our read-only workload.

---

## 6. Conclusion & Future Improvements

CineFinder shows that PostgreSQL with `pgvector` can handle end-to-end semantic movie recommendations directly inside the database. Using an HNSW index (`ef=40`), our system finds relevant movies across 10,000 records in **`0.81 ms`** with **`0.99` Recall@10**, while keeping standard SQL filtering and safe concurrent reads.

**Next Steps:**
1. **Conversational RAG Explanations:** Connect the retrieved movie plots (`rag_chat.py`) to an LLM so users get natural explanations grounded strictly in our database results.
2. **Hybrid Keyword + Vector Search:** Combine PostgreSQL full-text search with `pgvector` similarity using Reciprocal Rank Fusion (RRF) so exact actor or director names work just as well as plot descriptions.
3. **Scaling Up:** Test performance at 100,000+ movies and explore compressed vector types (`halfvec`) to keep memory and disk usage low.


## 7. Contributions


* **Aditya Paricharak:** PostgreSQL 16 + `pgvector` database setup, bulk data ingestion (`schema_and_load.sql`), 10000-row benchmark runs (`benchmark_and_filters.py`), Flask backend port `5001` configuration and API integration, `README.md` documentation, and GitHub repository management.
* **Evangeline Madhumitha Amala Andrew:** Developed the frontend interface (`frontend/index.html`, `script.js`, `style.css`), designed the database schema, and contributed to report writing and documentation.
HNSW/IVFFlat/B-tree indexing and SQL stored functions.(`indexes_and_functions.sql`),
* **Dave Majeed:** Proposed additional dataset for extra relational tables (languages and actors). Very solid idea that can futher be developed as an extenstion that can bring more complexity to the project.