from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------- Load Data ----------------
movies = pd.read_csv("data/processed/movies_clean.csv")

# ---------------- Load Models ----------------
tfidf_vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
tfidf_matrix = joblib.load("models/tfidf_matrix.joblib")
collaborative_matrix = joblib.load("models/collaborative_matrix.joblib")

# ---------------- Content-based recommendation ----------------
def recommend_content(title, k=10):
    if title not in movies['title'].values:
        return []
    idx = movies[movies['title'] == title].index[0]
    cosine_sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    similar_indices = cosine_sim.argsort()[-k-1:-1][::-1]
    return movies.iloc[similar_indices][['movieId', 'title', 'genres']].to_dict(orient="records")

# ---------------- Collaborative filtering recommendation ----------------
def recommend_collaborative(user_id, k=10):
    if user_id not in collaborative_matrix.index:
        return []
    user_ratings = collaborative_matrix.loc[user_id]
    top_movies = user_ratings.sort_values(ascending=False)[:k].index
    return movies[movies['movieId'].isin(top_movies)][['movieId', 'title', 'genres']].to_dict(orient="records")

# ---------------- Hybrid recommendation ----------------
def hybrid_recommend(title=None, user_id=None, k=10):
    content_recs = recommend_content(title, k) if title else []
    collab_recs = recommend_collaborative(user_id, k) if user_id else []

    # Merge results and remove duplicates by movieId
    combined = pd.DataFrame(content_recs + collab_recs).drop_duplicates(subset="movieId")
    return combined.head(k).to_dict(orient="records")

# ---------------- Routes ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})

@app.route("/api/recommend")
def api_recommend():
    title = request.args.get("title")   # movie title
    user = request.args.get("user")     # user id
    k = int(request.args.get("k", 10))
    user = int(user) if user else None
    recs = hybrid_recommend(title=title, user_id=user, k=k)
    return jsonify(recs)

@app.route("/api/suggest")
def suggest_movies():
    query = request.args.get("query", "").lower()
    suggestions = movies[movies["title"].str.lower().str.contains(query)].head(8)
    return jsonify(suggestions.to_dict(orient="records"))

if __name__ == "__main__":
    app.run(debug=True)
