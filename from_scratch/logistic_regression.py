"""Binary logistic regression with gradient descent on the cross-entropy. Same code as Regression/LogisticRegression.ipynb."""
import numpy as np


def cost_function(y, y_pred):
    n = len(y)
    # Adding a small constant to avoid log(0)
    epsilon = 1e-10
    cost = -(1 / n) * np.sum(y * np.log(y_pred + epsilon) + (1 - y) * np.log(1 - y_pred + epsilon))
    return cost


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gradient_descent(X, y, weights, bias, learning_rate=0.01, epochs=1000):
    n = len(y)

    for epoch in range(epochs):
        linear_pred = np.dot(X, weights) + bias
        y_pred = sigmoid(linear_pred)

        dW = (1 / n) * np.dot(X.T, (y_pred - y))
        dB = (1 / n) * np.sum(y_pred - y)

        weights -= learning_rate * dW
        bias -= learning_rate * dB

    return weights, bias


class LogisticRegression():

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None


    def fit(self , X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        self.weights, self.bias = gradient_descent(X, y, self.weights, self.bias,
                                                   learning_rate=self.learning_rate,
                                                   epochs=self.epochs)
    def predict_proba(self, X):
        # Returns the predicted probabilities for each class

        linear_pred = np.dot(X, self.weights) + self.bias
        return sigmoid(linear_pred)

    def predict(self, X):

        y_pred = self.predict_proba(X)
        class_pred = [0 if y <= 0.5 else 1 for y in y_pred]
        return np.array(class_pred)
