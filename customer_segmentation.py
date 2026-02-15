import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -------------------------
# 1. Load Dataset
# -------------------------
df = pd.read_csv("customer_data.csv")

# Select features
X = df[['Frequency', 'Spending']]

# -------------------------
# 2. Apply K-Means
# -------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# -------------------------
# 3. Evaluation
# -------------------------
score = silhouette_score(X, df['Cluster'])
print("Silhouette Score:", score)

# -------------------------
# 4. Visualization
# -------------------------
plt.figure(figsize=(8,5))

for cluster in range(3):
    cluster_data = df[df['Cluster'] == cluster]
    plt.scatter(cluster_data['Frequency'], cluster_data['Spending'], label=f'Cluster {cluster}')

plt.xlabel("Purchase Frequency")
plt.ylabel("Amount Spent")
plt.title("Customer Segmentation using K-Means")
plt.legend()
plt.show()
