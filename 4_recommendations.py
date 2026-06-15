import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import logging
import os

# FIXING COMPANY COMPLAINT: Adding logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# 1. Load the Cleaned Data
try:
    df = pd.read_csv('data/cleaned_data.csv')
    logging.info("Cleaned dataset loaded successfully! ✅")
except FileNotFoundError:
    logging.error("ERROR: cleaned_data.csv not found. Please run Step 2 first! ❌")
    exit()

# 2. Create the Customer-Product Matrix
logging.info("Creating Customer-Product matrix... (This might take 10-30 seconds)")

# WHY: We create a Pivot Table. Rows = Customers, Columns = Products, Values = Quantity bought.
# This format is required to calculate how similar products are based on who bought them.
product_matrix = df.pivot_table(
    index='CustomerID', 
    columns='Description', 
    values='Quantity', 
    aggfunc='sum'
).fillna(0) # Fill missing values with 0 (meaning the customer didn't buy that item)

logging.info("Customer-Product matrix created! ✅")

# 3. Calculate Cosine Similarity
logging.info("Calculating Cosine Similarity between products... (This might take 10-30 seconds)")

# WHY: We use Cosine Similarity. It measures the angle between product vectors.
# If Customer A buys X and Y, and Customer B buys X and Y, the angle is small (similarity is close to 1).
# We use .T to Transpose the matrix (flip rows/cols) so we compare PRODUCTS, not CUSTOMERS.
similarity_matrix = cosine_similarity(product_matrix.T)

# Convert the output back into a readable DataFrame with product names as row/column headers
similarity_df = pd.DataFrame(similarity_matrix, index=product_matrix.columns, columns=product_matrix.columns)

logging.info("Similarity matrix created successfully! ✅")

# 4. Test the Recommendation Engine
# Let's test it before saving! Let's find products similar to a popular item.
test_product = "WHITE HANGING HEART T-LIGHT HOLDER"

# FIXING COMPANY COMPLAINT: Error handling for edge cases (if a product name isn't in the data)
if test_product in similarity_df.columns:
    # Sort the products by similarity score in descending order
    # [1:6] means we skip the first one (the product itself, score 1.0) and get the next 5
    top_5_similar = similarity_df[test_product].sort_values(ascending=False)[1:6]
    
    logging.info(f"Top 5 products similar to '{test_product}':")
    for product, score in top_5_similar.items():
        # We round the score to 2 decimal places for neatness
        logging.info(f" - {product} (Similarity Score: {score:.2f})")
else:
    logging.warning(f"Test product '{test_product}' not found in the dataset.")

# 5. Save the matrix for our Streamlit App
# WHY: We use .pkl (pickle) instead of .csv because loading a massive matrix from CSV takes a long time. Pickle loads instantly.
if not os.path.exists('models'):
    os.makedirs('models')
    logging.info("Created 'models' folder. ✅")

try:
    similarity_df.to_pickle('models/similarity_matrix.pkl')
    logging.info("Similarity matrix saved to 'models/similarity_matrix.pkl' successfully! 🎉")
except Exception as e:
    logging.error(f"ERROR saving model: {e} ❌")