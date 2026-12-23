"""Decision tree (Gini) and random forest for classification. Same code as Trees/DecisionTree_RandomForest.ipynb."""
from collections import Counter

import numpy as np


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):

        self.tree = self._build_tree(X, y)

    def _gini(self, y):

        classes, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1 - sum(p ** 2 for p in probabilities)

    def _best_split(self, X, y):

        best_split = {'feature_index': None, 'threshold': None, 'score': float('inf')}
        n_samples, n_features = X.shape

        for feature_index in range(n_features):
            thresholds = np.unique(X[:, feature_index])
            for threshold in thresholds:
                left_mask = X[:, feature_index] <= threshold
                right_mask = ~left_mask

                if len(y[left_mask]) < self.min_samples_split or len(y[right_mask]) < self.min_samples_split:
                    continue

                left_gini = self._gini(y[left_mask])
                right_gini = self._gini(y[right_mask])
                weighted_avg_gini = (len(y[left_mask]) * left_gini + len(y[right_mask]) * right_gini) / len(y)

                if weighted_avg_gini < best_split['score']:
                    best_split = {
                        'feature_index': feature_index,
                        'threshold': threshold,
                        'score': weighted_avg_gini
                    }
        return best_split if best_split['score'] < float('inf') else None

    def _build_tree(self, X, y, depth=0):

        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        if depth == self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:
            return {'type': 'leaf', 'class': np.bincount(y).argmax()}

        best_split = self._best_split(X, y)
        if best_split is None:
            return {'type': 'leaf', 'class': np.bincount(y).argmax()}

        left_mask = X[:, best_split['feature_index']] <= best_split['threshold']
        right_mask = ~left_mask

        return {
            'type': 'node',
            'feature_index': best_split['feature_index'],
            'threshold': best_split['threshold'],
            'left': self._build_tree(X[left_mask], y[left_mask], depth + 1),
            'right': self._build_tree(X[right_mask], y[right_mask], depth + 1),
        }

    def predict(self, X):

        return np.array([self._predict_input(x, self.tree) for x in X])

    def _predict_input(self, x, node):

        if node['type'] == 'leaf':
            return node['class']
        if x[node['feature_index']] <= node['threshold']:
            return self._predict_input(x, node['left'])
        else:
            return self._predict_input(x, node['right'])


class RandomForest:
    def __init__(self, n_trees=10, max_depth=None, min_samples_split=2, max_features='sqrt'):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_trees):
            indices = np.random.choice(len(X), len(X), replace=True)
            X_sample = X[indices]
            y_sample = y[indices]

            if self.max_features == 'sqrt':
                n_features = int(np.sqrt(X.shape[1]))
            elif self.max_features == 'log2':
                n_features = int(np.log2(X.shape[1]))
            elif isinstance(self.max_features, int):
                n_features = self.max_features
            else:
                n_features = X.shape[1]

            feature_indices = np.random.choice(X.shape[1], n_features, replace=False)
            X_sample = X_sample[:, feature_indices]

            # Train Decision Tree
            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X_sample, y_sample)
            tree.feature_indices = feature_indices
            self.trees.append(tree)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X[:, tree.feature_indices]) for tree in self.trees])
        tree_preds = tree_preds.T

        y_pred = [Counter(row).most_common(1)[0][0] for row in tree_preds]
        return y_pred
