import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

# Paths
ratings_matrix_path = "data/processed/ratings_matrix.csv"
cf_matrix_path = "models/collaborative_matrix.joblib"

# Load ratings matrix
ratings_matrix = pd.read_csv(ratings_matrix_path, index_col=0)

# Compute cosine similarity between movies
similarity_matrix = cosine_similarity(ratings_matrix.T)  # transpose: items × users
similarity_df = pd.DataFrame(similarity_matrix,
                             index=ratings_matrix.columns,
                             columns=ratings_matrix.columns)

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(similarity_df, cf_matrix_path)

print("✅ Collaborative Filtering model trained & saved at:", cf_matrix_path)
