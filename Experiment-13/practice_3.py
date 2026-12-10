import time
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(random_state=42))
])

params = {
    "svm__kernel": ["linear", "rbf"],
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.01, 0.1]
}

searches = {
    "Grid Search": GridSearchCV(pipeline, params, cv=5),
    "Random Search": RandomizedSearchCV(pipeline, params, n_iter=8, cv=5, random_state=42)
}

for name, search in searches.items():
    start = time.time()
    search.fit(X_train, y_train)
    print(f"{name:<14} Time: {time.time() - start:.4f} s  "
          f"Test Accuracy: {search.score(X_test, y_test):.4f}")
