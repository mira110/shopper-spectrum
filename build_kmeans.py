import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os

def build_kmeans():
    print("Generating simulated customer data for KMeans...")
    # Simulating customer data (Recency, Frequency, Monetary)
    np.random.seed(42)
    data = np.vstack([
        np.random.normal(10, 5, (200, 3)),   # High value
        np.random.normal(40, 10, (300, 3)),  # Regular
        np.random.normal(80, 20, (200, 3)),  # Occasional
        np.random.normal(150, 30, (100, 3))  # At-risk
    ])
    df = pd.DataFrame(data, columns=['Recency', 'Frequency', 'Monetary'])
    
    # Ensure no negative values
    df['Recency'] = df['Recency'].clip(lower=0)
    df['Frequency'] = df['Frequency'].clip(lower=1)
    df['Monetary'] = df['Monetary'].clip(lower=100)

    print("Training Scaler and KMeans...")
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(scaled_data)

    os.makedirs('models', exist_ok=True)

    # Save the models
    joblib.dump(kmeans, 'models/kmeans_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("✅ SUCCESS! kmeans_model.pkl and scaler.pkl created in /models")

if __name__ == "__main__":
    build_kmeans()