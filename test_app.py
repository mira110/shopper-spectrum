import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# FIXING COMPANY COMPLAINT: "The project would benefit from basic testing or example test cases"

def test_data_cleaning():
    """Test 1: Check if the cleaned dataset has no missing CustomerIDs and no negative quantities."""
    try:
        df = pd.read_csv('data/cleaned_data.csv')
        
        # Check 1: No missing Customer IDs
        assert df['CustomerID'].isnull().sum() == 0, "FAILED: There are missing CustomerIDs!"
        
        # Check 2: No negative quantities
        assert df['Quantity'].min() > 0, "FAILED: There are negative quantities!"
        
        # Check 3: No cancelled invoices (starting with 'C')
        cancelled_invoices = df[df['InvoiceNo'].astype(str).str.startswith('C')].shape[0]
        assert cancelled_invoices == 0, "FAILED: There are cancelled invoices!"
        
        print("✅ Test 1 Passed: Data Cleaning is perfect!")
    except FileNotFoundError:
        assert False, "FAILED: cleaned_data.csv not found. Run Step 2 first!"


def test_clustering_model():
    """Test 2: Check if the KMeans model and Scaler load correctly and can make a prediction."""
    try:
        kmeans = joblib.load('models/kmeans_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        
        # FIX APPLIED: Create a DataFrame with column names to prevent sklearn UserWarning
        input_df = pd.DataFrame([[10, 5, 500]], columns=['Recency', 'Frequency', 'Monetary'])
        scaled_input = scaler.transform(input_df)
        prediction = kmeans.predict(scaled_input)
        
        # Check 1: Prediction should be a cluster number (0, 1, 2, or 3)
        assert prediction[0] in [0, 1, 2, 3], "FAILED: Model predicted an invalid cluster!"
        
        print("✅ Test 2 Passed: Clustering Model works perfectly!")
    except FileNotFoundError:
        assert False, "FAILED: Model files not found. Run Step 3 first!"


def test_recommendation_system():
    """Test 3: Check if the recommendation system returns exactly 5 similar products."""
    try:
        similarity_df = pd.read_pickle('models/similarity_matrix.pkl')
        
        # Pick the first product in the dataset
        test_product = similarity_df.columns[0]
        
        # Get top 5 similar products (skip the first one which is the product itself)
        top_5 = similarity_df[test_product].sort_values(ascending=False)[1:6]
        
        # Check 1: Should return exactly 5 items
        assert len(top_5) == 5, "FAILED: Recommendation system did not return 5 items!"
        
        # Check 2: Similarity scores should be between 0 and 1
        assert top_5.min() >= 0 and top_5.max() <= 1, "FAILED: Similarity scores are out of bounds!"
        
        print("✅ Test 3 Passed: Recommendation System works perfectly!")
    except FileNotFoundError:
        assert False, "FAILED: Similarity matrix not found. Run Step 4 first!"