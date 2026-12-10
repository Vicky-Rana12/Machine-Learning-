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
