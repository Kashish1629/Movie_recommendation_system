import pandas as pd

# Paths
movies_path = "data/raw/ml-latest-small/movies.csv"
ratings_path = "data/raw/ml-latest-small/ratings.csv"

# Load data
movies = pd.read_csv(movies_path)
ratings = pd.read_csv(ratings_path)

print("Movies dataset shape:", movies.shape)
print(movies.head())

print("\nRatings dataset shape:", ratings.shape)
print(ratings.head())
