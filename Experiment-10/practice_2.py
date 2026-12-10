from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = load_wine()
X_scaled = StandardScaler().fit_transform(data.data)

pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

print("Original Features :", X_scaled.shape[1])
print("Components Kept   :", pca.n_components_)
print(f"Variance Retained : {sum(pca.explained_variance_ratio_) * 100:.2f}%")
