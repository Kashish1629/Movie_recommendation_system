import pandas as pd
import re
import os

# Input & output paths
RAW_DATA_PATH = "data/raw/ml-latest-small/movies.csv"
PROCESSED_DATA_PATH = "data/processed/movies_clean.csv"

# Make sure processed folder exists
os.makedirs("data/processed", exist_ok=True)

# Load dataset
movies = pd.read_csv(RAW_DATA_PATH)

# Clean title -> remove year in brackets
def clean_title(title):
    return re.sub(r"\(\d{4}\)", "", title).strip()

movies["clean_title"] = movies["title"].apply(clean_title)

# Clean genres -> replace | with space
movies["clean_genres"] = movies["genres"].str.replace("|", " ", regex=False)

# Create combined features (title + genres)
movies["features"] = movies["clean_title"] + " " + movies["clean_genres"]

# Save processed data
movies.to_csv(PROCESSED_DATA_PATH, index=False)

print("✅ Movies dataset cleaned & saved at:", PROCESSED_DATA_PATH)
