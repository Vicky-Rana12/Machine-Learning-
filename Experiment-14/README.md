# Experiment 14: Introduction to Neural Networks

[← Back to All Experiments](../README.md)

## Demo Code

File: [`demo.py`](./demo.py)

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = load_digits()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("--- Neural Network Performance ---")
print(f"Test Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))
```

## Practice Problems 1 and 2: One versus two hidden layers, ReLU versus Tanh

File: [`practice_1.py`](./practice_1.py)

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

data = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("--- Problem 1: Hidden Layers ---")
for layers in [(32,), (64, 32)]:
    model = MLPClassifier(hidden_layer_sizes=layers, max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    print(f"{str(layers):<10}: {model.score(X_test, y_test):.4f}")

print("\n--- Problem 2: Activation Functions ---")
for act in ["relu", "tanh"]:
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation=act,
        max_iter=500,
        random_state=42
    )
    model.fit(X_train, y_train)
    print(f"{act:<10}: {model.score(X_test, y_test):.4f}")
```

## Practice Problem 3: Plot the loss curve

File: [`practice_2.py`](./practice_2.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

data = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

X_train = StandardScaler().fit_transform(X_train)

model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
model.fit(X_train, y_train)

plt.figure(figsize=(7, 5))
plt.plot(model.loss_curve_)
plt.xlabel("Iterations")
plt.ylabel("Training Loss")
plt.title("Neural Network Loss Curve")
plt.grid(True)
plt.show()
```
