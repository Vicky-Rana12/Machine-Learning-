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
