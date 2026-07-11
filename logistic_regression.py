"""
logistic_regression.py
-----------------------
Custom Logistic Regression implemented from scratch using gradient descent.

No sklearn.linear_model is used anywhere. The math (sigmoid, loss,
gradients, parameter updates) is written manually. Numpy is used only
for array operations (dot products, sums), not for the learning logic.
"""

import numpy as np


class LogisticRegressionCustom:
    """
    Binary logistic regression trained with batch gradient descent.

    z       = w . x + b
    y_hat   = sigmoid(z) = 1 / (1 + e^-z)
    loss    = Binary Cross Entropy
    """

    def __init__(self, learning_rate=0.01, epochs=2000, verbose=True, print_every=500):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.verbose = verbose
        self.print_every = print_every

        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    # -----------------------------------------------------------
    # Core math
    # -----------------------------------------------------------
    def sigmoid(self, z):
        """
        Numerically stable sigmoid.
        Large positive z -> close to 1, large negative z -> close to 0.
        Clipping z avoids overflow warnings from np.exp on extreme values.
        """
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _binary_cross_entropy(self, y_true, y_pred, epsilon=1e-15):
        """
        Loss = -(1/m) * sum( y*log(y_hat) + (1-y)*log(1-y_hat) )
        epsilon prevents log(0).
        """
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        m = y_true.shape[0]
        loss = -(1 / m) * np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        return loss

    # -----------------------------------------------------------
    # Training
    # -----------------------------------------------------------
    def fit(self, X, y):
        """
        Train weights and bias using batch gradient descent.

        Gradients (derived from Binary Cross Entropy w.r.t. w and b):
            dw = (1/m) * X^T . (y_hat - y)
            db = (1/m) * sum(y_hat - y)
        """
        m, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for epoch in range(self.epochs):
            z = np.dot(X, self.weights) + self.bias
            y_hat = self.sigmoid(z)

            error = y_hat - y
            dw = (1 / m) * np.dot(X.T, error)
            db = (1 / m) * np.sum(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            loss = self._binary_cross_entropy(y, y_hat)
            self.loss_history.append(loss)

            if self.verbose and epoch % self.print_every == 0:
                print(f"Epoch {epoch} Loss: {loss:.4f}")

        if self.verbose:
            print(f"Epoch {self.epochs - 1} Loss: {self.loss_history[-1]:.4f}")

        return self

    # -----------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------
    def predict_proba(self, X):
        """Return P(y=1) for each row in X."""
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)

    def predict(self, X, threshold=0.5):
        """Convert predicted probabilities into 0/1 class labels."""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
