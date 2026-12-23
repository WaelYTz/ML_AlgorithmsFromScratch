"""Small, fast checks. Run with: python -m pytest"""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.linear_model import LinearRegression as SkLinear
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from from_scratch import DecisionTree, LinearRegression, LogisticRegression, RandomForest


def split(load, stratify=True):
    X, y = load(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y if stratify else None)
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


def test_linear_regression_reaches_the_least_squares_solution():
    X = np.random.default_rng(0).normal(size=(200, 3))
    y = X @ np.array([2.0, -1.0, 0.5]) + 4.0
    model = LinearRegression(learning_rate=0.1, epochs=2000)
    model.fit(X, y)
    np.testing.assert_allclose(model.weights, [2.0, -1.0, 0.5], atol=1e-6)
    np.testing.assert_allclose(model.bias, 4.0, atol=1e-6)


def test_linear_regression_predicts_like_scikit_learn():
    X_train, X_test, y_train, _ = split(load_diabetes, stratify=False)
    model = LinearRegression(learning_rate=0.1, epochs=2000)
    model.fit(X_train, y_train)
    theirs = SkLinear().fit(X_train, y_train).predict(X_test)
    assert np.corrcoef(model.predict(X_test), theirs)[0, 1] > 0.999


def test_logistic_regression():
    X_train, X_test, y_train, y_test = split(load_breast_cancer)
    model = LogisticRegression(learning_rate=0.1, epochs=1000)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert (model.predict(X_test) == y_test).mean() > 0.95


def test_tree_respects_max_depth():
    X_train, _, y_train, _ = split(load_wine)
    model = DecisionTree(max_depth=2)
    model.fit(X_train, y_train)

    def depth(node):
        return 0 if node["type"] == "leaf" else 1 + max(depth(node["left"]), depth(node["right"]))

    assert depth(model.tree) <= 2


def test_forest_beats_guessing_the_biggest_class():
    np.random.seed(0)
    X_train, X_test, y_train, y_test = split(load_wine)
    model = RandomForest(n_trees=20, max_depth=4)
    model.fit(X_train, y_train)
    assert (np.array(model.predict(X_test)) == y_test).mean() > 0.85  # guessing gives 0.40
