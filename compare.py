"""Compare the from-scratch models with scikit-learn on the same 5-fold cross-validation splits.

    python compare.py

Prints the table shown in the README. The data sets ship with scikit-learn, so nothing is downloaded.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression as SkLinear
from sklearn.linear_model import LogisticRegression as SkLogistic
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from from_scratch import DecisionTree, LinearRegression, LogisticRegression, RandomForest

SEED = 0

# name, data set, loader, metric, our model, scikit-learn's model, scale the features first
RUNS = [
    ("Linear regression", "diabetes", load_diabetes, r2_score,
     lambda: LinearRegression(learning_rate=0.1, epochs=2000), SkLinear, True),
    ("Logistic regression", "breast cancer", load_breast_cancer, accuracy_score,
     lambda: LogisticRegression(learning_rate=0.1, epochs=1000), lambda: SkLogistic(max_iter=1000), True),
    ("Decision tree", "breast cancer", load_breast_cancer, accuracy_score,
     lambda: DecisionTree(max_depth=5), lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=2, random_state=SEED), False),
    ("Random forest, 50 trees", "breast cancer", load_breast_cancer, accuracy_score,
     lambda: RandomForest(n_trees=50, max_depth=5), lambda: RandomForestClassifier(50, max_depth=5, random_state=SEED), False),
    ("Decision tree", "wine", load_wine, accuracy_score,
     lambda: DecisionTree(max_depth=5), lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=2, random_state=SEED), False),
    ("Random forest, 50 trees", "wine", load_wine, accuracy_score,
     lambda: RandomForest(n_trees=50, max_depth=5), lambda: RandomForestClassifier(50, max_depth=5, random_state=SEED), False),
]


def cross_validate(load, metric, make_model, scale):
    """Mean score on the five held-out folds. The scaler is fitted on the training fold only."""
    X, y = load(return_X_y=True)
    folds = (KFold if metric is r2_score else StratifiedKFold)(5, shuffle=True, random_state=SEED)
    scores = []
    for train, test in folds.split(X, y):
        X_train, X_test = X[train], X[test]
        if scale:
            scaler = StandardScaler().fit(X_train)
            X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
        model = make_model()
        model.fit(X_train, y[train])
        scores.append(metric(y[test], model.predict(X_test)))
    return float(np.mean(scores))


def main():
    np.random.seed(SEED)  # the forest draws its bootstrap samples from NumPy's global generator
    print("| Model | Data | Metric | From scratch | scikit-learn |")
    print("|---|---|---|---:|---:|")
    for name, data, load, metric, ours, theirs, scale in RUNS:
        a, b = (cross_validate(load, metric, m, scale) for m in (ours, theirs))
        print(f"| {name} | {data} | {'R²' if metric is r2_score else 'accuracy'} | {a:.3f} | {b:.3f} |", flush=True)


if __name__ == "__main__":
    main()
