import pandas as pd
import pickle
from sklearn.cluster import KMeans

# Load Dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Train Model
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

# Save Model
with open("models/kmeans_model.pkl", "wb") as file:
    pickle.dump(kmeans, file)

print("Model trained and saved successfully.")