import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.title("Customer Segmentation using K-Means")

# Load dataset
df = pd.read_csv("customer_data.csv")

X = df[['Frequency', 'Spending']]

# Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Silhouette Score
score = silhouette_score(X, df['Cluster'])

st.write("### Silhouette Score:", score)

# Plot clusters
fig, ax = plt.subplots()

for cluster in range(3):
    cluster_data = df[df['Cluster'] == cluster]
    ax.scatter(cluster_data['Frequency'], cluster_data['Spending'], label=f'Cluster {cluster}')

ax.set_xlabel("Purchase Frequency")
ax.set_ylabel("Amount Spent")
ax.legend()

st.pyplot(fig)
