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
