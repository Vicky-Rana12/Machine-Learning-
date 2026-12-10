import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = load_wine()
X = data.data
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(f"Original Dimensions : {X.shape}")
print(f"Reduced Dimensions  : {X_pca.shape}")
print("\n--- Explained Variance Ratio ---")
print(pca.explained_variance_ratio_)

total_variance = sum(pca.explained_variance_ratio_) * 100
print(f"Total Variance Explained by 2 Components: {total_variance:.2f}%")

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis", edgecolor="k")
plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("PCA Projection of Wine Dataset")
handles, _ = scatter.legend_elements()
plt.legend(handles, data.target_names, title="Classes")
plt.grid(True, alpha=0.5)
plt.show()
