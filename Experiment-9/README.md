# Experiment 9: Hierarchical Clustering

[← Back to All Experiments](../README.md)

## Demo Code

File: [`demo.py`](./demo.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

data = load_iris()
X = data.data[:, [0, 2]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

Z = linkage(X_scaled, method="ward")

plt.figure(figsize=(10, 6))
dendrogram(Z)
plt.title("Hierarchical Clustering Dendrogram (Ward Linkage)")
plt.xlabel("Data Points (Indices)")
plt.ylabel("Euclidean Distance")
plt.axhline(y=10, color="r", linestyle="--")
plt.show()

model = AgglomerativeClustering(n_clusters=3, linkage="ward")
labels = model.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap="viridis", edgecolor="k")
plt.xlabel(data.feature_names[0])
plt.ylabel(data.feature_names[2])
plt.title("Agglomerative Clustering Results (K=3)")
plt.show()
```

## Practice Problem 1: Single, Complete and Ward dendrograms

File: [`practice_1.py`](./practice_1.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage

data = load_iris()
X_scaled = StandardScaler().fit_transform(data.data[:, [0, 2]])

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, method in zip(axes, ["single", "complete", "ward"]):
    dendrogram(linkage(X_scaled, method=method), ax=ax, no_labels=True)
    ax.set_title(f"{method.title()} Linkage")
    ax.set_xlabel("Data Points")
    ax.set_ylabel("Distance")
plt.tight_layout()
plt.show()
```

## Practice Problem 2: Execution time on a larger dataset

File: [`practice_2.py`](./practice_2.py)

```python
import time
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering, KMeans

X, _ = make_blobs(n_samples=10000, centers=3, random_state=42)

models = {
    "Hierarchical": AgglomerativeClustering(n_clusters=3, linkage="ward"),
    "K-Means": KMeans(n_clusters=3, random_state=42, n_init=10)
}

for name, model in models.items():
    start = time.time()
    model.fit_predict(X)
    print(f"{name:<13}: {time.time() - start:.4f} seconds")
```
