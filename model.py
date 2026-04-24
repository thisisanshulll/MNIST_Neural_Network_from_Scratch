"""
model.py — Neural Network from Scratch (NumPy only)

Architecture:
  Input (784) → Hidden1 (128, ReLU) → Hidden2 (128, ReLU) → Output (10, Softmax)

Supports two optimizers:
  - Gradient Descent (SGD with mini-batches)
  - Adam Optimizer
"""

import numpy as np
import pickle
import os


# ─────────────────────────────────────────────
#  Activation Functions
# ─────────────────────────────────────────────

def relu(z):
    """ReLU: max(0, z). Kills negative values."""
    return np.maximum(0, z)


def relu_derivative(z):
    """Derivative of ReLU: 1 if z > 0 else 0."""
    return (z > 0).astype(float)


def softmax(z):
    """
    Softmax: converts raw scores to probabilities.
    Subtracts max for numerical stability (avoids overflow).
    """
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# ─────────────────────────────────────────────
#  Loss Function
# ─────────────────────────────────────────────

def cross_entropy_loss(y_pred, y_true):
    """
    Cross-Entropy Loss for multi-class classification.
    y_pred: softmax probabilities (batch_size, 10)
    y_true: one-hot encoded labels (batch_size, 10)
    """
    n = y_pred.shape[0]
    # Clip predictions to avoid log(0) → -inf
    y_pred_clipped = np.clip(y_pred, 1e-9, 1.0)
    loss = -np.sum(y_true * np.log(y_pred_clipped)) / n
    return loss


# ─────────────────────────────────────────────
#  Neural Network Class
# ─────────────────────────────────────────────

class MLP:
    """
    Multi-Layer Perceptron (3-layer: 784 → 128 → 128 → 10)
    """

    def __init__(self):
        # ── Weight Initialization (He initialization for ReLU) ──
        # He init: scale by sqrt(2 / fan_in), works well with ReLU
        self.W1 = np.random.randn(784, 128) * np.sqrt(2 / 784)
        self.b1 = np.zeros((1, 128))

        self.W2 = np.random.randn(128, 128) * np.sqrt(2 / 128)
        self.b2 = np.zeros((1, 128))

        self.W3 = np.random.randn(128, 10) * np.sqrt(2 / 128)
        self.b3 = np.zeros((1, 10))

        # Cache for backprop (stores intermediate values)
        self.cache = {}

    def forward(self, X):
        """
        Forward Propagation:
        X → Z1 → A1 (ReLU) → Z2 → A2 (ReLU) → Z3 → A3 (Softmax)
        """
        # Layer 1
        Z1 = X @ self.W1 + self.b1       # Linear transform
        A1 = relu(Z1)                     # ReLU activation

        # Layer 2
        Z2 = A1 @ self.W2 + self.b2
        A2 = relu(Z2)

        # Output Layer
        Z3 = A2 @ self.W3 + self.b3
        A3 = softmax(Z3)                  # Softmax → probabilities

        # Save for backward pass
        self.cache = {"X": X, "Z1": Z1, "A1": A1,
                      "Z2": Z2, "A2": A2, "Z3": Z3, "A3": A3}
        return A3

    def backward(self, y_true):
        """
        Backpropagation using Chain Rule.
        Computes gradients for all weights and biases.

        Math:
          dL/dZ3 = A3 - y_true         (Softmax + CrossEntropy gradient)
          dL/dW3 = A2.T @ dZ3 / n
          dL/dZ2 = (dZ3 @ W3.T) * relu'(Z2)
          ... and so on back through the network
        """
        n = y_true.shape[0]             # batch size

        X  = self.cache["X"]
        Z1 = self.cache["Z1"]
        A1 = self.cache["A1"]
        Z2 = self.cache["Z2"]
        A2 = self.cache["A2"]
        A3 = self.cache["A3"]

        # ── Output layer gradient ──
        dZ3 = A3 - y_true                           # (n, 10)
        dW3 = A2.T @ dZ3 / n                        # (128, 10)
        db3 = np.sum(dZ3, axis=0, keepdims=True) / n

        # ── Hidden layer 2 gradient ──
        dA2 = dZ3 @ self.W3.T                       # (n, 128)
        dZ2 = dA2 * relu_derivative(Z2)             # element-wise: apply chain rule
        dW2 = A1.T @ dZ2 / n                        # (128, 128)
        db2 = np.sum(dZ2, axis=0, keepdims=True) / n

        # ── Hidden layer 1 gradient ──
        dA1 = dZ2 @ self.W2.T                       # (n, 128)
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = X.T @ dZ1 / n                         # (784, 128)
        db1 = np.sum(dZ1, axis=0, keepdims=True) / n

        return {"dW1": dW1, "db1": db1,
                "dW2": dW2, "db2": db2,
                "dW3": dW3, "db3": db3}

    def update_gd(self, grads, lr):
        """
        Gradient Descent Update:
          W = W - lr * dW
        """
        self.W1 -= lr * grads["dW1"]
        self.b1 -= lr * grads["db1"]
        self.W2 -= lr * grads["dW2"]
        self.b2 -= lr * grads["db2"]
        self.W3 -= lr * grads["dW3"]
        self.b3 -= lr * grads["db3"]

    def predict(self, X):
        """Returns predicted class labels."""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X, y_labels):
        """Compute accuracy given raw label array (not one-hot)."""
        preds = self.predict(X)
        return np.mean(preds == y_labels)

    def save(self, path):
        """Save all weights and biases to a file using pickle."""
        weights = {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
        }
        with open(path, "wb") as f:
            pickle.dump(weights, f)
        print(f"Model saved to '{path}'")

    def load(self, path):
        """Load weights and biases from a saved file."""
        with open(path, "rb") as f:
            weights = pickle.load(f)
        self.W1, self.b1 = weights["W1"], weights["b1"]
        self.W2, self.b2 = weights["W2"], weights["b2"]
        self.W3, self.b3 = weights["W3"], weights["b3"]
        print(f"Model loaded from '{path}'")


# ─────────────────────────────────────────────
#  Adam Optimizer (stateful — tracks moments)
# ─────────────────────────────────────────────

class AdamOptimizer:
    """
    Adam Optimizer:
      - Keeps running estimates of first moment (mean) and second moment (variance)
      - Bias-corrected updates
      - lr=0.001, β1=0.9, β2=0.999, ε=1e-8 are standard defaults
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0          # timestep counter

        # First moment (mean of gradients)
        self.m = {}
        # Second moment (uncentered variance of gradients)
        self.v = {}

    def update(self, model, grads):
        """Apply Adam update to model weights."""
        self.t += 1

        # Initialize moments on first call
        if not self.m:
            for key in grads:
                self.m[key] = np.zeros_like(grads[key])
                self.v[key] = np.zeros_like(grads[key])

        # Bias correction terms
        lr_t = self.lr * (np.sqrt(1 - self.beta2 ** self.t) /
                          (1 - self.beta1 ** self.t))

        for key in grads:
            # Update biased first moment estimate
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            # Update biased second raw moment estimate
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key] ** 2

        # Apply updates to model parameters
        model.W1 -= lr_t * self.m["dW1"] / (np.sqrt(self.v["dW1"]) + self.eps)
        model.b1 -= lr_t * self.m["db1"] / (np.sqrt(self.v["db1"]) + self.eps)
        model.W2 -= lr_t * self.m["dW2"] / (np.sqrt(self.v["dW2"]) + self.eps)
        model.b2 -= lr_t * self.m["db2"] / (np.sqrt(self.v["db2"]) + self.eps)
        model.W3 -= lr_t * self.m["dW3"] / (np.sqrt(self.v["dW3"]) + self.eps)
        model.b3 -= lr_t * self.m["db3"] / (np.sqrt(self.v["db3"]) + self.eps)
