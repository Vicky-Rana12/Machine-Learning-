# Experiment 12: Ensemble Learning

[← Back to All Experiments](../README.md)

## Demo Code

File: [`demo.py`](./demo.py)

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score

data = load_wine()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42)
}

print("--- Model Accuracy Comparison ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    print(f"{name:<15}: {score:.4f}")
```

## Practice Problem 1: Effect of the number of trees

File: [`practice_1.py`](./practice_1.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

trees = [10, 50, 100, 200, 500]
accuracies = []

for n in trees:
    model = RandomForestClassifier(n_estimators=n, random_state=42).fit(X_train, y_train)
    accuracies.append(model.score(X_test, y_test))
    print(f"Trees = {n:<4} Accuracy = {accuracies[-1]:.4f}")

plt.figure(figsize=(7, 5))
plt.plot(trees, accuracies, marker="o")
plt.xlabel("Number of Trees")
plt.ylabel("Testing Accuracy")
plt.title("Random Forest: Trees vs Accuracy")
plt.grid(True)
plt.show()
```

## Practice Problem 2: F1-score on a more complex dataset

File: [`practice_2.py`](./practice_2.py)

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import f1_score

X, y = make_classification(
    n_samples=5000, n_features=30, n_informative=15,
    n_classes=3, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    f1 = f1_score(y_test, model.predict(X_test), average="macro")
    print(f"{name:<15}: F1 = {f1:.4f}")
```

## Practice Problem 3: Add Gradient Boosting

File: [`practice_3.py`](./practice_3.py)

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
)
from sklearn.metrics import accuracy_score

data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "Gradient Boost": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name:<15}: {accuracy_score(y_test, model.predict(X_test)):.4f}")
```
