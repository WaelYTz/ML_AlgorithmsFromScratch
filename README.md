# Machine learning algorithms from scratch

Linear regression, logistic regression, a decision tree and a random forest, written in plain NumPy. Each one is
checked against scikit-learn on the same data, and they come out almost the same:

| Model | Data | Metric | From scratch | scikit-learn |
|---|---|---|---:|---:|
| Linear regression | diabetes | R² | 0.489 | 0.489 |
| Logistic regression | breast cancer | accuracy | 0.981 | 0.979 |
| Decision tree | breast cancer | accuracy | 0.931 | 0.937 |
| Random forest, 50 trees | breast cancer | accuracy | 0.953 | 0.958 |
| Decision tree | wine | accuracy | 0.916 | 0.921 |
| Random forest, 50 trees | wine | accuracy | 0.983 | 0.978 |

Mean of 5-fold cross-validation with the same folds for both columns. `python compare.py` prints this table in about a
minute. With 178 to 569 rows per data set, differences this small are noise, not a win for either side.

## What is inside

| Model | How it works | Code | Notebook |
|---|---|---|---|
| Linear regression | gradient descent on the mean squared error | [`linear_regression.py`](from_scratch/linear_regression.py) | [notebook](Regression/LinearRegression.ipynb) |
| Logistic regression | sigmoid and gradient descent on the cross-entropy, two classes | [`logistic_regression.py`](from_scratch/logistic_regression.py) | [notebook](Regression/LogisticRegression.ipynb) |
| Decision tree | tries every observed value of every feature and keeps the split with the lowest Gini impurity | [`trees.py`](from_scratch/trees.py) | [notebook](Trees/DecisionTree_RandomForest.ipynb) |
| Random forest | bootstrap samples, a random set of features per tree, majority vote | [`trees.py`](from_scratch/trees.py) | [notebook](Trees/DecisionTree_RandomForest.ipynb) |

The notebooks explain each step on a tiny example. The files in `from_scratch/` hold the same classes, ready to import.

## Run it

```bash
git clone https://github.com/WaelYTz/ML_AlgorithmsFromScratch.git
cd ML_AlgorithmsFromScratch
pip install -r requirements.txt

python compare.py        # the table above
python -m pytest         # 5 quick checks
```

```python
from from_scratch import RandomForest

model = RandomForest(n_trees=50, max_depth=5)
model.fit(X_train, y_train)          # NumPy arrays, class labels 0, 1, 2, ...
predictions = model.predict(X_test)
```

## Where it differs from scikit-learn

- **Forest:** each tree gets one random set of features. scikit-learn draws a new set at every split.
- **Tree:** thresholds are values seen in the data. scikit-learn uses the midpoint between two values.
- **Logistic regression:** no regularisation. scikit-learn adds an L2 penalty by default.
- **Speed:** this is Python code made for reading, so it is much slower than scikit-learn.

## License

[GPL-3.0](LICENSE)
