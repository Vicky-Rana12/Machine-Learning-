# Experiment 8: K-Means Clustering

[← Back to All Experiments](../README.md)

## Demo Code

File: [`demo.py`](./demo.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data = load_wine()
X = data.data[:, [0, 9]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertias = []
K_range = range(1, 9)

for k in K_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertias.append(model.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(K_range, inertias, marker="o", linestyle="--", color="b")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method for Optimal K")
plt.grid(True)
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap="viridis", edgecolor="k")
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200, c="red", marker="X", label="Centroids"
)
plt.xlabel(data.feature_names[0])
plt.ylabel(data.feature_names[9])
plt.title("K-Means Clustering (K=3)")
plt.legend()
plt.show()
```

## Practice Problem 1: Mall Customer Segmentation

File: [`practice_1.py`](./practice_1.py)

```python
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
```

## Practice Problem 2: Silhouette Score for K = 2, 3, 4, 5

File: [`practice_2.py`](./practice_2.py)

```python
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = load_wine()
X_scaled = StandardScaler().fit_transform(data.data[:, [0, 9]])

for k in [2, 3, 4, 5]:
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"K = {k}  Silhouette Score = {score:.4f}")
```
