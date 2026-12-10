# Experiment 11: Model Evaluation and Cross-Validation

[← Back to All Experiments](../README.md)

## Demo Code

File: [`demo.py`](./demo.py)

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

print("--- Single Split Evaluation Metrics ---")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=data.target_names))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model_pipeline, X, y, cv=cv, scoring="accuracy")

print("\n--- 5-Fold Cross-Validation ---")
print("Scores per fold :", [round(s, 4) for s in scores])
print(f"Mean CV Accuracy: {scores.mean():.4f}")
print(f"Standard Dev    : {scores.std():.4f}")
```

## Practice Problem 1: Manual calculation for [[50, 10], [5, 100]]

File: [`practice_1.py`](./practice_1.py)

```python
TN, FP, FN, TP = 50, 10, 5, 100

accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * precision * recall / (precision + recall)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
```

## Practice Problem 2: 5-fold versus 10-fold

File: [`practice_2.py`](./practice_2.py)

```python
import time
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer()

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

for k in [5, 10]:
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    start = time.time()
    scores = cross_val_score(pipeline, data.data, data.target, cv=cv)
    print(f"{k:>2}-Fold  Mean: {scores.mean():.4f}  Std: {scores.std():.4f}  "
          f"Time: {time.time() - start:.4f} s")
```

## Practice Problem 3: KNN and SVM with the same CV strategy

File: [`practice_3.py`](./practice_3.py)

```python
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
```
