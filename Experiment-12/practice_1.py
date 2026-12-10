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
