import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# 1. Load the Cleaned Data
try:
    df = pd.read_csv('data/cleaned_data.csv')
    logging.info("Cleaned dataset loaded successfully! ✅")
except FileNotFoundError:
    logging.error("ERROR: cleaned_data.csv not found. ❌")
    exit()

# --- CONTENT-BASED FILTERING ---
# WHY: Collaborative filtering groups products based on WHO bought them.
# Content-Based filtering groups products based on their NAME/DESCRIPTION.
# Combining both gives highly accurate "Similar Items".
logging.info("Calculating Content-Based Filtering (TF-IDF)...")

# Get unique product names
unique_products = df['Description'].dropna().unique().tolist()

# Create TF-IDF Matrix (converts text to numbers based on word importance)
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(unique_products)

# Calculate Cosine Similarity between text
content_sim_matrix = cosine_similarity(tfidf_matrix)

# Convert to DataFrame
content_sim_df = pd.DataFrame(content_sim_matrix, index=unique_products, columns=unique_products)
logging.info("Content-Based matrix created! ✅")

# --- TRENDING & BEST SELLERS (Cold Start Solution) ---
# WHY: For new users with no history, we recommend what is popular overall.
logging.info("Calculating Trending & Best Sellers...")

# Calculate total quantity sold per product
trending_df = df.groupby('Description')['Quantity'].sum().reset_index()
trending_df = trending_df.sort_values(by='Quantity', ascending=False).head(50)
logging.info("Trending products calculated! ✅")

# --- SAVE MODELS ---
if not os.path.exists('models'):
    os.makedirs('models')

content_sim_df.to_pickle('models/content_similarity.pkl')
trending_df.to_csv('models/trending_data.csv', index=False)

logging.info("Advanced models saved successfully! 🎉")