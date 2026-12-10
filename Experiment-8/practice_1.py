import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

cols = ["Annual Income (k$)", "Spending Score (1-100)"]

if os.path.exists("Mall_Customers.csv"):
    df = pd.read_csv("Mall_Customers.csv")
else:
    print("Mall_Customers.csv not found: using SYNTHETIC sample data")
    rng = np.random.default_rng(42)
    centres = [(25, 20), (25, 80), (55, 50), (90, 20), (90, 80)]
    points = np.vstack([rng.normal(c, 7, size=(40, 2)) for c in centres])
    df = pd.DataFrame(points, columns=cols)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[cols])

inertias = []
for k in range(1, 11):
    inertias.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_)

plt.figure(figsize=(7, 4))
plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("K")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method - Mall Customers")
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)
centres = scaler.inverse_transform(kmeans.cluster_centers_)

plt.figure(figsize=(7, 5))
plt.scatter(df[cols[0]], df[cols[1]], c=df["Cluster"], cmap="viridis", edgecolor="k")
plt.scatter(centres[:, 0], centres[:, 1], s=200, c="red", marker="X", label="Centroids")
plt.xlabel(cols[0])
plt.ylabel(cols[1])
plt.title("Customer Segments")
plt.legend()
plt.show()
