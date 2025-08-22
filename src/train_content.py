import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import joblib
import os

# Paths
movies_path = "data/processed/movies_clean.csv"
vectorizer_path = "models/tfidf_vectorizer.joblib"
matrix_path = "models/tfidf_matrix.joblib"

# Load movies
movies = pd.read_csv(movies_path)

# TF-IDF Vectorizer on features (title + genres)
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["features"])

# Save models
os.makedirs("models", exist_ok=True)
joblib.dump(tfidf, vectorizer_path)
joblib.dump(tfidf_matrix, matrix_path)

print("✅ Content-based model trained & saved at:", vectorizer_path, matrix_path)
