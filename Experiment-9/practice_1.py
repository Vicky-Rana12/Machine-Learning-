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
