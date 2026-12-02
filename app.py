from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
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

LANGUAGE_TO_CODE = {
    "English": "en", "Hindi": "hi", "Telugu": "te", "Tamil": "ta",
    "Malayalam": "ml", "Kannada": "kn", "Korean": "ko", "Japanese": "ja",
    "French": "fr", "Spanish": "es", "German": "de", "Chinese": "zh",
}
CODE_TO_LANGUAGE = {code: name for name, code in LANGUAGE_TO_CODE.items()}
GENRE_ALIASES = {"Sci-Fi": "Science Fiction"}

app = Flask(__name__, static_folder="frontend")
CORS(app)

print("Loading Nomic embedding model...")
embedding_model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
print("Ready! CineFinder is connected to PostgreSQL stored functions.")


# ==========================================
# 2. FRONTEND ROUTES
# ==========================================
@app.route("/")
def serve_index():
    return send_from_directory("frontend", "index.html")


@app.route("/<path:filename>")
def serve_static_files(filename):
    return send_from_directory("frontend", filename)


# ==========================================
# 3. API ENDPOINT (CALLS POSTGRES STORED FUNCTION)
# ==========================================
@app.route("/api/search", methods=["POST"])
def api_search():
    payload = request.get_json(silent=True) or {}
    description = (payload.get("description") or "").strip()
    if not description:
        return jsonify({"error": "Please enter a movie description."}), 400

    # Only task requiring Python: convert user text to a 768d vector
    raw_vec = embedding_model.encode(f"search_query: {description}")
    query_vector = "[" + ",".join(f"{num:.6f}" for num in raw_vec) + "]"

    # Clean optional filter inputs
    year_filter = int(payload["year"]) if payload.get("year") else None
    lang_name = payload.get("language")
    lang_code = LANGUAGE_TO_CODE.get(lang_name, lang_name.lower()) if lang_name else None
    genre_raw = payload.get("genre")
    genre_filter = GENRE_ALIASES.get(genre_raw, genre_raw) if genre_raw else None
    limit = int(payload.get("limit") or 10)

    # Delegate ALL filtering, indexing, and ranking to PostgreSQL
    db_connection = psycopg2.connect(**DATABASE_SETTINGS)
    try:
        with db_connection.cursor() as cursor:
            cursor.execute(
                "SELECT * FROM search_movies_semantic(%s::vector, %s, %s, %s, %s, %s, %s);",
                (query_vector, year_filter, lang_code, genre_filter, None, limit, 40),
            )
            rows = cursor.fetchall()
        db_connection.commit()
    finally:
        db_connection.close()

    movies_response = []
    for _, title, year, genre, lang, rating, plot, similarity in rows:
        movies_response.append({
            "title": title,
            "release_year": year,
            "genre": genre or "Unknown",
            "language": CODE_TO_LANGUAGE.get(lang, (lang or "Unknown").upper()),
            "description": plot or "Description unavailable.",
            "similarity": round(float(similarity), 4) if similarity is not None else None,
            "age_rating": f"TMDB {round(float(rating), 1)}/10" if rating is not None else "Not Rated",
            "minimum_age": None,
            "poster_url": "",
        })

    return jsonify({"movies": movies_response})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)