import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
import pickle
import os

def build_models():
    try:
        print("Step 1: Loading cleaned data...")
        df = pd.read_csv('data/cleaned_data.csv')
        print(f"Data loaded! Found {len(df)} rows.")

        print("Step 2: Cleaning data...")
        df = df.dropna(subset=['CustomerID'])
        df['Description'] = df['Description'].astype(str).fillna('')
        
        # Get unique items
        items_df = df.drop_duplicates(subset='StockCode')[['StockCode', 'Description']].reset_index(drop=True)
        
        # KEEP ONLY THE TOP 5000 ITEMS TO AVOID MEMORY CRASH
        # If your app needs all items, you will need a computer with more RAM
        if len(items_df) > 5000:
            print(f"Too many items ({len(items_df)}). Trimming to 5000 to save memory...")
            items_df = items_df.head(5000)
            
        print(f"Working with {len(items_df)} unique items.")

        # ---------------------------------------------------------
        # BUILD CONTENT SIMILARITY
        # ---------------------------------------------------------
        print("Step 3: Building Content Similarity (using TF-IDF)...")
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(items_df['Description'])
        
        content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
        print("Content Similarity built successfully!")

        # ---------------------------------------------------------
        # BUILD COLLABORATIVE SIMILARITY
        # ---------------------------------------------------------
        print("Step 4: Building Collaborative Similarity (this takes a moment)...")
        
        # Filter original df to only include our 5000 items
        df_filtered = df[df['StockCode'].isin(items_df['StockCode'])]
        
        # Create pivot table
        user_item_matrix = df_filtered.pivot_table(
            index='CustomerID', 
            columns='StockCode', 
            values='Quantity', 
            aggfunc='sum', 
            fill_value=0
        )
        
        # Ensure columns match the order of items_df
        user_item_matrix = user_item_matrix[items_df['StockCode']]
        
        # Convert to sparse format to save memory, then transpose
        item_matrix_sparse = sparse.csr_matrix(user_item_matrix.T)
        
        # Calculate similarity safely
        similarity_matrix = cosine_similarity(item_matrix_sparse)
        print("Collaborative Similarity built successfully!")

        # ---------------------------------------------------------
        # SAVE THE .PKL FILES
        # ---------------------------------------------------------
        print("Step 5: Saving .pkl files...")
        os.makedirs('models', exist_ok=True)

        with open('models/similarity_matrix.pkl', 'wb') as f:
            pickle.dump(similarity_matrix, f)

        with open('models/content_similarity.pkl', 'wb') as f:
            pickle.dump(content_similarity, f)
            
        with open('models/items_df.pkl', 'wb') as f:
            pickle.dump(items_df, f)

        print("✅ SUCCESS! All .pkl files have been created in the 'models' folder.")

    except Exception as e:
        print("❌ ERROR OCCURRED!")
        print(e)

if __name__ == "__main__":
    build_models()