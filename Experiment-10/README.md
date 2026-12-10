# Experiment 10: Principal Component Analysis

[← Back to All Experiments](../README.md)

## Demo Code

File: [`demo.py`](./demo.py)

```python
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
```

## Practice Problem 1: PCA on the Breast Cancer dataset

File: [`practice_1.py`](./practice_1.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = load_breast_cancer()
X_scaled = StandardScaler().fit_transform(data.data)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"Total Variance Explained: {sum(pca.explained_variance_ratio_) * 100:.2f}%")

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=data.target, cmap="viridis", edgecolor="k")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Projection of Breast Cancer Dataset")
handles, _ = scatter.legend_elements()
plt.legend(handles, data.target_names, title="Classes")
plt.show()
```

## Practice Problem 2: Components needed for 95% variance

File: [`practice_2.py`](./practice_2.py)

```python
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
```

## Practice Problem 3: Logistic Regression with and without PCA

File: [`practice_3.py`](./practice_3.py)

```python
import time
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

pca = PCA(n_components=2)
sets = {
    "Original (13 features)": (X_train, X_test),
    "PCA (2 components)": (pca.fit_transform(X_train), pca.transform(X_test))
}

for name, (train, test) in sets.items():
    start = time.time()
    model = LogisticRegression(max_iter=1000, random_state=42).fit(train, y_train)
    acc = model.score(test, y_test)
    print(f"{name:<24} Accuracy: {acc:.4f}  Time: {time.time() - start:.4f} s")
```
