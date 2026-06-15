import pandas as pd
import datetime as dt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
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

# 2. Calculate Total Spend per row
# WHY: We need to know how much money was spent on each transaction to calculate the Monetary value later.
df['TotalSpend'] = df['Quantity'] * df['UnitPrice']

# 3. Convert InvoiceDate to datetime format
# WHY: We need to do math with dates (subtract dates to find Recency). Pandas needs them in datetime format to do this.
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# 4. Calculate Recency, Frequency, Monetary (RFM)
logging.info("Calculating RFM values...")

# WHY: We set the "latest date" as the day after the last transaction in the dataset.
# This acts as our "present day" so Recency makes sense.
latest_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

# Group by CustomerID and calculate R, F, M
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (latest_date - x.max()).days,  # Recency: Days since last purchase
    'InvoiceNo': 'nunique',                                 # Frequency: Number of unique purchases
    'TotalSpend': 'sum'                                     # Monetary: Total money spent
})

# Rename the columns to be clear
rfm.columns = ['Recency', 'Frequency', 'Monetary']

logging.info("RFM values calculated! ✅")

# 5. Scale the Data
# WHY: KMeans uses distance (Euclidean) to group things. 
# If we don't scale, Monetary (in thousands) will overpower Recency (in days). 
# StandardScaler makes all values sit on the same scale (like a standard bell curve).
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# 6. Apply KMeans Clustering
# WHY: We choose 4 clusters based on the business requirement to find High-Value, Regular, Occasional, and At-Risk customers.
logging.info("Running KMeans Clustering...")
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# 7. Label the Clusters
# WHY: The algorithm just gives numbers (0,1,2,3). We need to translate those numbers into business-friendly names.
# To know which number is which, we look at the average RFM values per cluster (you will see this in the terminal output).
cluster_labels = {
    0: 'Regular',      # Medium frequency, medium spend
    1: 'At-Risk',      # High Recency (hasn't bought in a long time)
    2: 'High-Value',   # Low Recency, High Frequency, High Monetary
    3: 'Occasional'    # Low Frequency, Low Monetary
}
rfm['Segment'] = rfm['Cluster'].map(cluster_labels)

logging.info("Clusters created and labeled! ✅")

# Display the average RFM values for each segment so we can verify our labels
logging.info("Average RFM values per Segment:")
print(rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().round(2))
print("\n")

# Count how many customers are in each segment
logging.info("Number of customers in each Segment:")
print(rfm['Segment'].value_counts())

# 8. Save the Models and Data
# FIXING COMPANY COMPLAINT: Error handling - Check if folder exists before saving
if not os.path.exists('models'):
    os.makedirs('models')
    logging.info("Created 'models' folder. ✅")

# WHY: We save the KMeans model and Scaler using joblib so our Streamlit Web App can use them later to predict NEW customers.
# We don't want to train the model every time someone opens the website!
joblib.dump(kmeans, 'models/kmeans_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

# Save the final RFM data with segments
rfm.to_csv('data/rfm_data.csv')

logging.info("Models saved to 'models/' folder and RFM data saved successfully! 🎉")