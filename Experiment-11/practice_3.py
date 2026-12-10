from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

data = load_breast_cancer()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(random_state=42)
}

for name, model in models.items():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])
    scores = cross_val_score(pipeline, data.data, data.target, cv=cv, scoring="accuracy")
    print(f"{name}: Mean CV Accuracy = {scores.mean():.4f}, Std = {scores.std():.4f}")
