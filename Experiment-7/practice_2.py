from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

for kernel in ["linear", "rbf"]:
    model = SVC(kernel=kernel, random_state=42)
    model.fit(X_train, y_train)
    print(f"{kernel:<8} SVM Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
