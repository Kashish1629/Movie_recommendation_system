import pandas as pd
import os

# Input & output paths
RAW_DATA_PATH = "data/raw/ml-latest-small/ratings.csv"
PROCESSED_DATA_PATH = "data/processed/ratings_matrix.csv"

# Make sure processed folder exists
os.makedirs("data/processed", exist_ok=True)

# Load ratings
ratings = pd.read_csv(RAW_DATA_PATH)

# Pivot table: rows = userId, columns = movieId, values = rating
ratings_matrix = ratings.pivot(index="userId", columns="movieId", values="rating")

# Fill NaN with 0 (since many users haven’t rated many movies)
ratings_matrix = ratings_matrix.fillna(0)

# Save processed data
ratings_matrix.to_csv(PROCESSED_DATA_PATH)

print("✅ Ratings matrix created & saved at:", PROCESSED_DATA_PATH)
