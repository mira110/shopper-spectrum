Shopper Spectrum: Customer Segmentation & Smart AI Recommendations
📣 Problem Statement
The global e-commerce industry generates vast amounts of transaction data daily. This project examines transaction data from an online retail business to uncover patterns in customer purchase behavior, segment customers using RFM analysis, and develop a hybrid product recommendation system.

🏗️ Architecture & Data Flow
Fixing Complaint: Explaining how data flows through the system.

Raw Data (data/Online Retail.csv)
➡️ Data Cleaning (1_data_cleaning.py) ➡️ Outputs cleaned_data.csv
➡️ RFM & Clustering (3_rfm_clustering.py) ➡️ Outputs kmeans_model.pkl, scaler.pkl, rfm_data.csv
➡️ Recommendation Engine (4_recommendations.py & 5_advanced_reco.py) ➡️ Outputs similarity matrices
➡️ Streamlit Web App (app.py) ➡️ Loads the .pkl models to make real-time predictions and recommendations.
🛠️ Design Decisions & Justifications
Fixing Complaint: Justification of why specific approaches were chosen.

Why KMeans Clustering? KMeans is highly efficient for large numerical datasets (like RFM) and provides easily interpretable cluster centers to label customer segments.
Why Collaborative Filtering? Instead of just showing popular items, CF recommends items based on what similar users purchased, providing personalized discovery.
Why StandardScaler? KMeans uses Euclidean distance. Without scaling, Monetary values (in thousands) would completely overpower Recency values (in days).
Why Drop Missing CustomerIDs? Without a CustomerID, we cannot track an individual's Recency, Frequency, or Monetary value, making them impossible to segment.
🚀 How to Run This Project
Install the required libraries:
pip install -r requirements.txt
Run the data pipeline in order
python 1_data_cleaning.py
python 3_rfm_clustering.py
python 4_recommendations.py
python 5_advanced_reco.py
Run the Unit Tests to verify the logic:
python -m pytest test_app.py -v
Launch the Web Application
streamlit run app.py
Testing
Fixing Complaint: The project would benefit from basic testing or example test cases.
The test_app.py file contains unit tests using pytest:

Validates that data cleaning removed nulls correctly.
Validates that the KMeans model loads and can predict a segment.
Validates that the recommendation system returns exactly 5 similar items.
📱 Streamlit App Features
Hybrid AI Recommendations: Uses search history, cart, and wishlist to generate "Because you searched for..." and "Frequently Bought Together" sections.
Customer Segmentation: Input Recency, Frequency, and Monetary values to predict customer value segment.
Real-world Catalog: Features professional e-commerce products across Electronics, Fashion, Home Decor, etc.
Export Features: Download segmentation predictions as CSV.
Professional UI: Amazon/Flipkart style layout with high-contrast accessibility.