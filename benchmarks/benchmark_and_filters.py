import time
import pandas as pd
import matplotlib.pyplot as plt
import psycopg2
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATABASE_SETTINGS = {
    "host": "localhost",
    "port": 5433,
    "dbname": "movies_db",
    "user": "postgres",
    "password": "password",
}

# 10 diverse vibe queries for a solid evaluation benchmark
BENCHMARK_QUERIES = [
    "Friends going on a crazy road trip and getting into trouble",
    "A lonely detective solving a dark murder mystery in a rainy city",
    "Heartwarming animated adventure about family and growing up",
    "High stakes bank heist with a clever team of criminals",
    "Slow burn romantic drama set in Europe during summer",
    "Astronauts stranded in deep space fighting to survive",
    "Underdog sports team overcoming the odds to win the championship",
    "Psychological thriller with a shocking plot twist at the end",
    "Medieval fantasy quest with magic, dragons, and ancient kingdoms",
    "Satirical workplace comedy about corporate burnout",
]

NUM_RESULTS = 10
IVF_PROBES_LIST = [1, 5, 10, 20]  # 1%, 5%, 10%, and 20% of 100 clusters
HNSW_EF_LIST = [10, 20, 40, 100]


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def vector_to_pg_string(embedding_array):
    """Turn a list of numbers into the '[0.1,0.2,...]' text format pgvector expects."""
    return "[" + ",".join(f"{num:.6f}" for num in embedding_array) + "]"


def run_vector_query(
    cursor,
    query_vector,
    num_results=10,
    use_exact_scan=False,
    ivf_probes=None,
    hnsw_ef_search=None,
    where_clause="",
):
    """Run a Cosine Distance (<=>) query with optional metadata filters and index tuning."""
    cursor.execute("BEGIN;")

    if use_exact_scan:
        # Force Postgres to skip indexes and scan all 10,000 movies
        cursor.execute("SET LOCAL enable_indexscan = off;")
        cursor.execute("SET LOCAL enable_bitmapscan = off;")

    if ivf_probes is not None:
        # Force Postgres to use the IVFFlat index instead of falling back to seq scan
        cursor.execute("SET LOCAL enable_seqscan = off;")
        cursor.execute(f"SET LOCAL ivfflat.probes = {int(ivf_probes)};")

    if hnsw_ef_search is not None:
        # Force Postgres to use the HNSW index instead of falling back to seq scan
        cursor.execute("SET LOCAL enable_seqscan = off;")
        cursor.execute(f"SET LOCAL hnsw.ef_search = {int(hnsw_ef_search)};")

    filter_sql = f"WHERE {where_clause}" if where_clause else ""

    search_sql = f"""
        SELECT entertainment_id, name, year, genre, rating,
               ROUND((1 - (embedding <=> %s::vector))::numeric, 4) AS cosine_similarity
        FROM movies
        {filter_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """

    start_time = time.perf_counter()
    cursor.execute(search_sql, (query_vector, query_vector, num_results))
    matched_movies = cursor.fetchall()
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    cursor.execute("COMMIT;")
    return matched_movies, elapsed_ms


def calculate_recall(exact_matches, approx_matches):
    """Measure what fraction of the Exact Top-K IDs were found by the approximate index."""
    if not exact_matches:
        return 1.0
    exact_ids = {row[0] for row in exact_matches}
    approx_ids = {row[0] for row in approx_matches}
    return len(exact_ids.intersection(approx_ids)) / len(exact_ids)


def save_benchmark_chart(benchmark_df, output_path="recall_latency_chart.png"):
    """Create a clean Recall vs. Latency chart ready for the Quarto report."""
    plt.figure(figsize=(8, 5))

    for index_type, marker, color in [
        ("Exact KNN", "D", "#333333"),
        ("IVFFlat", "o", "#1a73e8"),
        ("HNSW", "s", "#e37400"),
    ]:
        subset = benchmark_df[benchmark_df["Index Type"] == index_type]
        plt.plot(
            subset["Avg Latency (ms)"],
            subset["Avg Recall@10"],
            marker=marker,
            linewidth=2,
            markersize=8,
            label=index_type,
            color=color,
        )
        # Label each point with its parameter value (e.g., probes=5, ef=40)
        for _, row in subset.iterrows():
            plt.annotate(
                row["Setting"],
                (row["Avg Latency (ms)"], row["Avg Recall@10"]),
                textcoords="offset points",
                xytext=(6, -4),
                fontsize=8,
            )

    plt.title("Recall@10 vs. Query Latency (10,000 Movies, 768d Nomic Embeddings)")
    plt.xlabel("Average Query Latency (ms) — Lower is Faster")
    plt.ylabel("Average Recall@10 — Higher is More Accurate")
    plt.ylim(0.0, 1.08)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved chart to: {output_path}")


# ==========================================
# 3. MAIN WORKFLOW
# ==========================================
def main():
    print("Loading Nomic embedding model...")
    embedding_model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)

    print(f"Encoding {len(BENCHMARK_QUERIES)} benchmark queries...")
    query_vectors = [
        vector_to_pg_string(embedding_model.encode(f"search_query: {text}"))
        for text in BENCHMARK_QUERIES
    ]

    db_connection = psycopg2.connect(**DATABASE_SETTINGS)
    db_connection.autocommit = True

    try:
        with db_connection.cursor() as cursor:
            # --------------------------------------------------
            # PART 1: PARAMETER SWEEP (EXACT vs IVFFLAT vs HNSW)
            # --------------------------------------------------
            cursor.execute("DROP INDEX IF EXISTS idx_movies_ivfflat;")
            cursor.execute("DROP INDEX IF EXISTS idx_movies_hnsw CASCADE;")

            # Warm up Postgres cache with 1 throwaway query
            run_vector_query(cursor, query_vectors[0], NUM_RESULTS, use_exact_scan=True)

            print("\n=== PART 1: Running Exact KNN Baseline (10 queries) ===")
            exact_baseline = []
            exact_times = []
            for q_vec in query_vectors:
                matches, ms = run_vector_query(cursor, q_vec, NUM_RESULTS, use_exact_scan=True)
                exact_baseline.append(matches)
                exact_times.append(ms)

            benchmark_rows = [{
                "Index Type": "Exact KNN",
                "Setting": "exact",
                "Avg Latency (ms)": round(sum(exact_times) / len(exact_times), 2),
                "Avg Recall@10": 1.00,
            }]

            # Sweep IVFFlat probes (lists = 100 is sqrt(10000))
            print("=== Building IVFFlat (lists=100) & sweeping probes ===")
            cursor.execute("""
                CREATE INDEX idx_movies_ivfflat
                ON movies USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)
            for probes in IVF_PROBES_LIST:
                times, recalls = [], []
                for idx, q_vec in enumerate(query_vectors):
                    matches, ms = run_vector_query(cursor, q_vec, NUM_RESULTS, ivf_probes=probes)
                    times.append(ms)
                    recalls.append(calculate_recall(exact_baseline[idx], matches))
                benchmark_rows.append({
                    "Index Type": "IVFFlat",
                    "Setting": f"probes={probes}",
                    "Avg Latency (ms)": round(sum(times) / len(times), 2),
                    "Avg Recall@10": round(sum(recalls) / len(recalls), 3),
                })

            cursor.execute("DROP INDEX idx_movies_ivfflat;")

            # Sweep HNSW ef_search
            print("=== Building HNSW (m=16, ef_construction=64) & sweeping ef_search ===")
            cursor.execute("""
                CREATE INDEX idx_movies_hnsw
                ON movies USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
            """)
            # Warm up HNSW index in memory
            run_vector_query(cursor, query_vectors[0], NUM_RESULTS, hnsw_ef_search=40)

            for ef_val in HNSW_EF_LIST:
                times, recalls = [], []
                for idx, q_vec in enumerate(query_vectors):
                    matches, ms = run_vector_query(cursor, q_vec, NUM_RESULTS, hnsw_ef_search=ef_val)
                    times.append(ms)
                    recalls.append(calculate_recall(exact_baseline[idx], matches))
                benchmark_rows.append({
                    "Index Type": "HNSW",
                    "Setting": f"ef={ef_val}",
                    "Avg Latency (ms)": round(sum(times) / len(times), 2),
                    "Avg Recall@10": round(sum(recalls) / len(recalls), 3),
                })

            benchmark_df = pd.DataFrame(benchmark_rows)
            benchmark_df.to_csv("benchmark_results.csv", index=False)
            save_benchmark_chart(benchmark_df)

            print("\n=========== PARAMETER SWEEP RESULTS ===========")
            print(benchmark_df.to_string(index=False))

            # --------------------------------------------------
            # PART 2: METADATA FILTERING + HNSW INTERACTION
            # --------------------------------------------------
            print("\n=== PART 2: Testing Metadata Filtering + HNSW Post-Filtering ===")
            # Add B-tree indexes on year and rating for metadata filtering
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_movies_year ON movies (year);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_movies_rating ON movies (rating);")

            # Note: %% is required so psycopg2 treats % as a literal SQL wildcard
            filter_scenarios = [
                ("Broad Filter (year >= 2000)", "year >= 2000"),
                (
                    "Strict Filter (Comedy, year >= 2000, rating >= 7.0)",
                    "genre ILIKE '%%Comedy%%' AND year >= 2000 AND rating >= 7.0",
                ),
            ]

            filter_rows = []
            for scenario_name, where_sql in filter_scenarios:
                # 1. Exact KNN with metadata filter (ground truth)
                exact_filtered = []
                exact_f_times = []
                for q_vec in query_vectors:
                    matches, ms = run_vector_query(
                        cursor, q_vec, NUM_RESULTS, use_exact_scan=True, where_clause=where_sql
                    )
                    exact_filtered.append(matches)
                    exact_f_times.append(ms)

                avg_exact_count = sum(len(m) for m in exact_filtered) / len(exact_filtered)
                filter_rows.append({
                    "Filter Scenario": scenario_name,
                    "Method": "Exact KNN",
                    "Avg Returned (of 10)": round(avg_exact_count, 1),
                    "Avg Latency (ms)": round(sum(exact_f_times) / len(exact_f_times), 2),
                    "Avg Recall@10": 1.00,
                })

                # 2. HNSW post-filtering at ef_search=40 (default) vs ef_search=200 (wider net)
                for ef_val in [40, 200]:
                    hnsw_times, hnsw_recalls, returned_counts = [], [], []
                    for idx, q_vec in enumerate(query_vectors):
                        matches, ms = run_vector_query(
                            cursor, q_vec, NUM_RESULTS, hnsw_ef_search=ef_val, where_clause=where_sql
                        )
                        hnsw_times.append(ms)
                        returned_counts.append(len(matches))
                        hnsw_recalls.append(calculate_recall(exact_filtered[idx], matches))

                    filter_rows.append({
                        "Filter Scenario": scenario_name,
                        "Method": f"HNSW (ef={ef_val})",
                        "Avg Returned (of 10)": round(sum(returned_counts) / len(returned_counts), 1),
                        "Avg Latency (ms)": round(sum(hnsw_times) / len(hnsw_times), 2),
                        "Avg Recall@10": round(sum(hnsw_recalls) / len(hnsw_recalls), 3),
                    })

            filter_df = pd.DataFrame(filter_rows)
            filter_df.to_csv("filter_results.csv", index=False)

            print("\n=========== METADATA FILTERING RESULTS ===========")
            print(filter_df.to_string(index=False))
            print("==================================================")
            print("Saved benchmark_results.csv, filter_results.csv, and recall_latency_chart.png!")

    finally:
        db_connection.close()


if __name__ == "__main__":
    main()