"""Linear regression with gradient descent on the mean squared error. Same code as Regression/LinearRegression.ipynb."""
import numpy as np


def mse(y_true, y_pred):
    # Calculate and return the Mean Squared Error
    return np.mean((y_true - y_pred) ** 2)


def gradient_descent(X, y, weights, bias, learning_rate=0.01, epochs=1000):
    # Implement Gradient Descent to optimize weights and bias
    n = len(y)
    for epoch in range(epochs):
        y_pred = np.dot(X, weights) + bias

        dW = -(2/n) * np.dot(X.T, (y - y_pred))
        dB = -(2/n) * np.sum(y - y_pred)

        weights -= learning_rate * dW
        bias -= learning_rate * dB
    return weights, bias


class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        # Initialize weights and bias, then use gradient descent to optimize
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        self.weights, self.bias = gradient_descent(X, y, self.weights, self.bias,
                                                   learning_rate=self.learning_rate,
                                                   epochs=self.epochs)
    def predict(self, X):
        # Make predictions using the learned weights and bias
        return np.dot(X, self.weights) + self.bias
