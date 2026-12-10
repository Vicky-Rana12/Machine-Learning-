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
