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
