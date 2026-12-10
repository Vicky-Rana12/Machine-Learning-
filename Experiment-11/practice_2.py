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
