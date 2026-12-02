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

TOP_K_CONTEXT = 5  # Number of retrieved movies to feed into the RAG context


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def vector_to_pg_string(embedding_array):
    """Convert a Python vector into the '[0.1,0.2,...]' string format pgvector expects."""
    return "[" + ",".join(f"{num:.6f}" for num in embedding_array) + "]"


def retrieve_movies(cursor, query_vector, min_year=None, genre_filter=None, min_rating=None, top_k=5):
    """Step 1 (Retrieve): Pull the Top-K matching movies from Postgres using HNSW + optional filters."""
    where_conditions = []
    sql_params = [query_vector]

    if min_year:
        where_conditions.append("year >= %s")
        sql_params.append(int(min_year))

    if genre_filter:
        where_conditions.append("genre ILIKE %s")
        sql_params.append(f"%{genre_filter}%")

    if min_rating:
        where_conditions.append("rating >= %s")
        sql_params.append(float(min_rating))

    where_sql = f"WHERE {' AND '.join(where_conditions)}" if where_conditions else ""
    sql_params.extend([query_vector, top_k])

    search_sql = f"""
        SELECT name, year, genre, rating, description,
               ROUND((1 - (embedding <=> %s::vector))::numeric, 4) AS cosine_similarity
        FROM movies
        {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """

    cursor.execute("BEGIN;")
    cursor.execute("SET LOCAL hnsw.ef_search = 40;")
    cursor.execute(search_sql, tuple(sql_params))
    retrieved_rows = cursor.fetchall()
    cursor.execute("COMMIT;")
    return retrieved_rows


def build_rag_prompt(user_query, retrieved_movies):
    """Step 2 (Augment): Package the retrieved Postgres rows into a grounded LLM prompt."""
    context_lines = []
    for rank, (title, year, genre, rating, description, sim) in enumerate(retrieved_movies, start=1):
        short_plot = (description or "No plot available.")[:220].strip()
        context_lines.append(
            f"{rank}. {title} ({year}) | Genre: {genre} | Rating: {rating}/10 | Match: {sim}\n"
            f"   Plot: {short_plot}..."
        )

    context_block = "\n".join(context_lines)
    augmented_prompt = (
        "SYSTEM: You are a movie recommender. Recommend ONLY movies from the Context below.\n"
        f"USER QUERY: {user_query}\n\n"
        f"RETRIEVED CONTEXT (from PostgreSQL + pgvector):\n{context_block}"
    )
    return augmented_prompt


def generate_grounded_response(user_query, retrieved_movies):
    """Step 3 (Generate): Produce a grounded conversational recommendation from the retrieved context."""
    if not retrieved_movies:
        return "I couldn't find any movies matching that exact combination of vibe and filters. Try loosening your year or rating filter!"

    top_pick = retrieved_movies[0]
    top_title, top_year, top_genre, top_rating, top_plot, top_sim = top_pick

    lines = [
        f"Based on your vibe (\"{user_query}\"), here is your top grounded pick from our database:\n",
        f"  ★ Top Pick: {top_title} ({top_year}) — Rated {top_rating}/10 [{top_genre}] (Cosine Similarity: {top_sim})",
        f"    Why it fits: {(top_plot or 'Matches your requested theme closely.')[:200].strip()}...\n",
        "  Other strong matches you might like:",
    ]

    for title, year, genre, rating, _, sim in retrieved_movies[1:]:
        lines.append(f"  - {title} ({year}) | {genre} | Rating: {rating}/10 | Match: {sim}")

    return "\n".join(lines)


# ==========================================
# 3. INTERACTIVE CHAT LOOP
# ==========================================
def main():
    print("Loading Nomic embedding model...")
    embedding_model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)

    db_connection = psycopg2.connect(**DATABASE_SETTINGS)
    db_connection.autocommit = True

    print("\n=== CS 561 Conversational RAG Movie Search ===")
    print("Type a movie vibe to search, or type 'quit' to exit.\n")

    try:
        with db_connection.cursor() as cursor:
            while True:
                user_query = input("What vibe are you looking for? > ").strip()
                if user_query.lower() in {"quit", "exit", "q"}:
                    print("Goodbye!")
                    break
                if not user_query:
                    continue

                # Optional metadata filters (press Enter to skip any filter)
                min_year = input("  Min release year (or Enter to skip): ").strip() or None
                genre_filter = input("  Genre filter (e.g. Comedy, Drama, or Enter to skip): ").strip() or None
                min_rating = input("  Min rating (e.g. 7.0, or Enter to skip): ").strip() or None

                # 1. Embed query -> 2. Retrieve from Postgres -> 3. Augment -> 4. Generate
                query_vector = vector_to_pg_string(embedding_model.encode(f"search_query: {user_query}"))
                retrieved_movies = retrieve_movies(
                    cursor, query_vector, min_year, genre_filter, min_rating, top_k=TOP_K_CONTEXT
                )

                print("\n--- [RAG Step 2: Grounded Context Passed to Generator] ---")
                print(build_rag_prompt(user_query, retrieved_movies))

                print("\n--- [RAG Step 3: Grounded Recommendation] ---")
                print(generate_grounded_response(user_query, retrieved_movies))
                print("\n" + "=" * 55 + "\n")

    finally:
        db_connection.close()


if __name__ == "__main__":
    main()